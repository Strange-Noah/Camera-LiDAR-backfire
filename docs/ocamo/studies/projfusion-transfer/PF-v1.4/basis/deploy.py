"""One idempotent PF-v1.4 basis pilot. Run from an authenticated OExCa controller."""
import argparse, hashlib, json, os, sys, time, zlib
from pathlib import Path

HERE=Path(__file__).resolve().parent
PF=HERE.parent
STUDY=PF.parent
sys.path.extend(map(str,(PF,STUDY/'PF-v1.3')))
TAG='basis31a'
NAME='pf14-dev-'+TAG
OUT=('original.gz','virtual.gz','probes.gz','paired.json','metrics.json')
CAP=.20
LEASE=1800
def hashof(b):return hashlib.sha256(b).hexdigest()
def metadata():
    prior=json.loads((PF/'angles/delivery.json').read_bytes())
    inv=(PF/'inventory.json').read_bytes()
    assert hashof(inv)==prior['prior_inventory_sha256']
    inv=json.loads(inv)
    assert not inv['formal_started'] and inv['development']
    assert prior['inputs']==[v['sha256'] for v in inv['inputs']]
    assert all(r['jobs']==264 and r['frames']==40 for r in inv['inputs'])
    return prior,inv

def package():
    prior,inv=metadata()
    files={}
    layers=((STUDY/'PF-v1.2','pf_backend.py batch.py check_gpu.py'),
            (STUDY/'PF-v1.3','scene.py online13.py transport.py'),
            (PF,'pipeline.py'), (HERE,'pf_basis.py score_basis.py'))
    for folder,names in layers:
        for name in names.split():files[name]=(folder/name).read_text()
    modules=list(files)
    for folder,names in ((STUDY/'PF-v1.2','environment.json prepare_offline.py restore_runtime.py'),
                         (STUDY/'PF-v1.0','requirements-target.txt artifacts.json')):
        for name in names.split():files[name]=(folder/name).read_text()
    rt=json.loads((STUDY/'PF-v1.2/registry.json').read_bytes())['cuda']
    code=(PF/'worker.py').read_text()
    head,after=code.split("    runstep('pressure',",1)
    worker=head+"""    runstep('paired',[py,'pf_basis.py',data],prj,env,watch=True)
    out={k:save(k,(data/k).read_bytes()) for k in ('original.gz','virtual.gz','probes.gz')}
    state('inference_closed',outputs=out)
    # The two score objects and old scalar results enter only after both predictions close.
    for name,(url,dg) in job['post'].items():xfer(url,digest=dg,file=data/name)
    runstep('evaluation',[py,'score_basis.py',data],prj,env)
    for k in ('paired.json','metrics.json'):out[k]=save(k,(data/k).read_bytes())
    state('verified',outputs=out,readback=True)
def main(j):
"""+after.split('def main(j):\n',1)[1]
    compile(worker,'worker.py','exec')
    for k,v in files.items():
        if k.endswith('.py'):compile(v,k,'exec')
    return prior,inv,files,modules,worker,rt

def stage():
    prior,inv,files,modules,worker,rt=package()
    prefix=base+TAG+'/'
    assert inv['prefix']==base and prior['prefix']==base+'angles27a/'
    assert not s.list_objects_v2(Bucket=B,Prefix=prefix,MaxKeys=1)['KeyCount']
    spec=json.loads(get(prior['prefix']+'spec.json',prior['spec_sha256']))
    pkg=json.loads(get(base+'pack-27a/report',inv['pack_manifest']['sha256']))
    assert pkg['verified'] and pkg['packets']==inv['inputs']
    orig=json.loads(get(base+'dev27a/spec.json',inv['leases'][0]['spec_sha256']))
    assert hashof((PF/'worker.py').read_bytes())==orig['bootstrap']
    for k,v in files.items():
        if k not in ('pf_basis.py','score_basis.py'):
            assert hashof(v.encode())==spec['files'][k],k
    manifest=json.loads(files['artifacts.json'])
    src=manifest['root'].split(B+'/')[1]
    def sig(key,write=False):return sign(key,write,3900)
    for k,item in manifest['objects'].items():
        assert s.head_object(Bucket=B,Key=src+k)['ContentLength']==item['bytes']
    links={k:sig(src+k) for k in manifest['objects']}
    links['runtime.tar.gz']=sig(rt['key'])
    post={'archived.gz':[sig(prior['prefix']+'scalar.gz'),prior['outputs']['scalar.gz']['sha256']]}
    inputs=[]
    for i,x in enumerate(inv['inputs']):
        key=base+'pack-27a/input'+str(i)
        assert s.head_object(Bucket=B,Key=key)['ContentLength']==x['bytes']
        inputs.append(sig(key))
        post[f'score{i}']=[sig(base+f'pack-27a/score{i}'),x['score']['sha256']]
    for k in [rt['key'],prior['prefix']+'scalar.gz',base+'pack-27a/score0',base+'pack-27a/score1']:
        assert s.head_object(Bucket=B,Key=k)['ContentLength']>0
    desc=dict(tag=TAG,parent=prior['spec_sha256'],input_hashes=prior['inputs'],
              usage='Two T565 scenes, 48 control + 48 virtual tracks, 16 front probes, no Test',
              files={k:sha(v.encode()) for k,v in files.items()},bootstrap=sha(worker.encode()),
              controller=sha(Path(__file__).read_bytes()),post={k:v[1] for k,v in post.items()},
              cap_usd=CAP,seconds=LEASE)
    freeze=sha(enc(desc))
    obj=dict(freeze=freeze,worker=worker,files=files,modules=modules,runtime=rt,links=links,
             input=inputs,packets=pkg['packets'],post=post,
             out={k:[sig(prefix+k,True),sig(prefix+k)] for k in (*OUT,'done')},state=sig(prefix+'state',True))
    content=zlib.compress(enc(obj),9)
    key=base+'temporary/'+TAG+'-'+sha(content)[:16]
    put(prefix+'spec.json',enc(desc))
    put(prefix+'grant-id.json',enc(dict(key=key,digest=sha(content))))
    put(key,content)
    return key,sha(content),freeze

def available(name):
    return bool(s.list_objects_v2(Bucket=B,Prefix=base+TAG+'/'+name,MaxKeys=1)['KeyCount'])

def finish():
    from score_basis import summary
    prefix=base+TAG+'/'
    until=time.monotonic()+LEASE+180
    if not available('created.json') and not available('done'):
        raise RuntimeError('No confirmed launch. Inspect claim and reconcile before revoking the grant.')
    # An absent list immediately after create can reflect eventual consistency.
    missing=0
    while True:
        alive=poll.existing(NAME)
        missing=0 if alive else missing+1
        if not alive and (available('done') or missing>=5):break
        if time.monotonic()>=until:raise RuntimeError('Check the registered pod and reconcile provider state')
        time.sleep(15)
    if available('grant-id.json'):
        grant=json.loads(get(prefix+'grant-id.json'))
        key=grant['key']
        assert key==base+'temporary/'+TAG+'-'+grant['digest'][:16]
        if s.list_objects_v2(Bucket=B,Prefix=key,MaxKeys=1)['KeyCount']:
            get(key,grant['digest'])
            s.delete_object(Bucket=B,Key=key)
            assert not s.list_objects_v2(Bucket=B,Prefix=key,MaxKeys=1)['KeyCount']
    if not available('done'):raise RuntimeError('No final receipt. Reconcile claim and provider history, no repeat admission.')
    done=json.loads(get(prefix+'done'))
    get(prefix+'spec.json',done['freeze'])
    assert done['stage']=='verified' and done['readback'] and set(done['outputs'])==set(OUT)
    outputs={k:get(prefix+k,v['sha256']) for k,v in done['outputs'].items()}
    metrics=json.loads(outputs['metrics.json'])
    rows=json.loads(outputs['paired.json'])
    assert summary(rows)==metrics
    import csv
    with (PF/'angles/tracks.csv').open() as f:table=[r for r in csv.DictReader(f) if r['mode']=='24']
    assert len(table)==48
    for row,y in zip(rows,table):
        assert row['index']==int(y['index']) and all(row[k]==y[k] for k in ('view','crop','arm'))
        assert abs(row['archive']['last']-float(y['ref']))<1e-5
        assert row['archive']['stable']==(y['stable_ref']=='True')
    ok=(metrics['front_control_max_deg']<1e-4 and metrics['archived_stability_changes']==0
        and metrics['max_camera_error_m']<5e-5)
    receipt=enc(dict(tag=TAG,freeze=done['freeze'],outputs=done['outputs'],absent=True,grant_removed=True,
                     paired_control=ok,billing='check provider invoice',scientific_review='pending'))
    if available('readback.json'):assert receipt==get(prefix+'readback.json')
    else:put(prefix+'readback.json',receipt)
    print('readback',prefix,receipt.decode(),json.dumps(metrics,indent=2),flush=True)

def main():
    if not __debug__:raise RuntimeError('assertions required')
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['dry','run','verify'])
    a=ap.parse_args()
    package()
    if a.action=='dry':
        print('Package, prior receipt and Python compile checks passed. Offline only.')
        return
    global s,B,base,get,sign,put,enc,sha,poll
    if not os.getenv('AWS_ENDPOINT_URL_S3') or not Path('~/.runpod/config.toml').expanduser().is_file():
        raise SystemExit('Use the existing OExCa controller profile, AWS_ENDPOINT_URL_S3 and RunPod config.')
    os.umask(0o077)
    from packctl import s,B,base,get,sign,put,enc,sha
    import poll
    if a.action=='run' and not available('spec.json'):
        assert not poll.existing(NAME)
        assert (.28+.015)*LEASE/3600<CAP
        key,digest,freeze=stage()
        put(base+TAG+'/claim.json',enc(dict(freeze=freeze,created=time.time())))
        try:
            pod=poll.acquire(NAME,sign(key,ttl=2100),digest,False,seconds=LEASE,waiting=1200)
        except TimeoutError as exc:
            if str(exc)=='no matching stock' and not poll.existing(NAME):
                get(key,digest)
                s.delete_object(Bucket=B,Key=key)
                assert not s.list_objects_v2(Bucket=B,Prefix=key,MaxKeys=1)['KeyCount']
                put(base+TAG+'/no-stock.json',enc(dict(freeze=freeze,grant_removed=True)))
            raise
        put(base+TAG+'/created.json',enc(dict(data=poll.view(pod),pod_id=pod['id'])))
    finish()

if __name__=='__main__':main()
