"""The last preflight stage. Admits the two development inputs only, after a failed large-batch check."""
from handoff import *
def stage(tag):
    parent=json.loads(Path('pf14/preflight.json').read_bytes())
    assert parent['stage']=='DEVELOPMENT_ONLY' and not parent['replay_gate']
    assert not existing('pf14-dev-dev27a') and not existing('pf14-dev-verify27a')
    assert sha(get(base+'verify27a/done'))==parent['private_receipts']['verify27a']
    assert not existing('pf14-dev-fallback27a')
    prev=get(base+'fallback27a/done')
    previous=json.loads(prev)
    assert previous['stage']=='error'
    test=previous['measurement']['comparisons'][1]
    assert test['kind']=='batch24' and test['passed']==False and test['n']==1920
    new=base+tag+'/'
    assert not s.list_objects_v2(Bucket=B,Prefix=new,MaxKeys=1)['KeyCount']
    spec=json.loads(get(base+'dev27a/spec.json',parent['controls']['pressure']))
    pkg=json.loads(get(base+spec['pack']+'/report'))
    assert pkg['verified'] and spec['pack']=='pack-27a'
    files={};modules=[]
    for d,items in [('v12',['pf_backend.py','batch.py','check_gpu.py']),('v13',['scene.py','online13.py','transport.py']),('pf14',['pipeline.py','fast.py','single.py','fallback.py'])]:
        for n in items:files[n]=Path(d,n).read_text();modules.append(n)
    for n in ('environment.json','prepare_offline.py','restore_runtime.py'):files[n]=Path('v12',n).read_text()
    for n in ('requirements-target.txt','artifacts.json'):files[n]=Path(n).read_text()
    for k,y in files.items():
        if k not in ('pipeline.py','single.py','fallback.py'):assert spec['dependencies'][k]==sha(y.encode())
    worker=Path('pf14/worker.py').read_text()
    assert sha(worker.encode())==spec['bootstrap']
    head,tail=worker.split("    runstep('pressure',",1)
    worker=head+"""    runstep('qualified',[py,'fallback.py',data,json.dumps([r['frames'] for r in records])],prj,env,watch=True)
    snap=json.loads((data/'snapshot.json').read_bytes())
    assert snap['stage']=='qualified' and snap['speed']['n']==2640 and snap['comparisons'][0]['n']==1920
    state('verified',measurement=snap,readback=True)
def main(j):
"""+tail.split('def main(j):\n',1)[1]
    compile(worker,'worker.py','exec')
    a=json.loads(files['artifacts.json'])
    rt=json.load(open('v12/registry.json'))['cuda']
    links={k:sign(a['root'].split(B+'/')[1]+k) for k in a['objects']}
    links['runtime.tar.gz']=sign(rt['key'])
    inputs=[sign(base+spec['pack']+'/input'+str(i)) for i in range(2)]
    descriptor=dict(parent=parent['controls'],previous=sha(prev),usage='single-sample eager qualification, 24 already excluded',tag=tag,
        files={k:sha(v.encode()) for k,v in files.items()},bootstrap=sha(worker.encode()),qualifier=sha(Path(__file__).read_bytes()))
    put(new+'spec.json',enc(descriptor))
    obj=dict(freeze=sha(enc(descriptor)),worker=worker,files=files,modules=modules,runtime=rt,links=links,
             input=inputs,packets=pkg['packets'],out={'done':[sign(new+'done',True),sign(new+'done')]},state=sign(new+'state',True))
    content=zlib.compress(enc(obj),9)
    key=base+'temporary/'+tag+'-'+sha(content)[:16]
    put(key,content)
    st=dict(key=key,digest=sha(content),freeze=obj['freeze'],created=time.time())
    Path(tag+'.staged').write_bytes(enc(st))
    print('fallback staged',obj['freeze'],flush=True)
if __name__=='__main__':
    tag=sys.argv[1]
    assert tag=='single27a'
    stage(tag)
    launch(tag)
