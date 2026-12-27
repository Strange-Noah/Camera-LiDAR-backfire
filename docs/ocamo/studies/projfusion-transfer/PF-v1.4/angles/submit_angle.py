"""Deploy one development-only angle replay. Reuse parent control/worker and same receipts."""
from handoff import *
def stage(tag):
    assert tag=='angles27a'
    new=base+tag+'/'
    prior=json.loads(Path('pf14/inventory.json').read_bytes())
    assert prior['prefix']==base and not prior['formal_started']
    spec=json.loads(get(base+'dev27a/spec.json',prior['leases'][0]['spec_sha256']))
    pkg=json.loads(get(base+'pack-27a/report',prior['pack_manifest']['sha256']))
    assert spec['pack']=='pack-27a' and pkg['verified'] and pkg['packets']==prior['inputs']
    assert not s.list_objects_v2(Bucket=B,Prefix=new,MaxKeys=1)['KeyCount']
    files={};modules=[]
    for d,items in [('v12',['pf_backend.py','batch.py','check_gpu.py']),('v13',['scene.py','online13.py','transport.py']),('pf14',['pipeline.py','fast.py']),('pf14/angles',['replay_angle.py','post_angle.py'])]:
        for n in items:files[n]=Path(d,n).read_text();modules.append(n)
    for n in ('environment.json','prepare_offline.py','restore_runtime.py'):files[n]=Path('v12',n).read_text()
    for n in ('requirements-target.txt','artifacts.json'):files[n]=Path(n).read_text()
    for k,y in files.items():
        if k not in ('pipeline.py','replay_angle.py','post_angle.py'):assert spec['dependencies'][k]==sha(y.encode())
    worker=Path('pf14/worker.py').read_text()
    assert sha(worker.encode())==spec['bootstrap']
    head,tail=worker.split("    runstep('pressure',",1)
    worker=head+"""    runstep('paired',[py,'replay_angle.py',data],prj,env,watch=True)
    outputs={}
    for file in ['scalar.gz','batch24.gz']:
        outputs[file]=save(file,(data/file).read_bytes())
    state('inference_closed',outputs=outputs)
    # Only after both streams are committed is scoring material fetched.
    for name,(url,dg) in job['post'].items():xfer(url,digest=dg,file=data/name)
    runstep('score',[py,'post_angle.py',data],prj,env)
    snap=json.loads((data/'snapshot.json').read_bytes())
    assert snap['stage']=='angles'
    outputs['angles.json']=save('angles.json',(data/'angles.json').read_bytes())
    state('verified',measurement=snap,outputs=outputs,readback=True)
def main(j):
"""+tail.split('def main(j):\n',1)[1]
    compile(worker,'worker.py','exec')
    a=json.loads(files['artifacts.json'])
    rt=json.load(open('v12/registry.json'))['cuda']
    def sig(k,w=False):return sign(k,w,3900)
    links={k:sig(a['root'].split(B+'/')[1]+k) for k in a['objects']}
    links['runtime.tar.gz']=sig(rt['key'])
    inputs=[sig(base+'pack-27a/input'+str(i)) for i in range(2)]
    post={}
    for i in range(2):
        post[f'score{i}']=[sig(base+f'pack-27a/score{i}'),prior['inputs'][i]['score']['sha256']]
        post[f'rows{i}.gz']=[sig(base+f'dev27a/rows{i}.gz'),prior['outputs'][i]['data']['sha256']]
    names=['scalar.gz','batch24.gz','angles.json','done']
    descriptor=dict(parent='fd811477b6b7e0438a026949240fa4d393c389e0',usage='paired SO3 angle replay, two T565 scenes, 48 tracks x 40 frames each',tag=tag,
        files={k:sha(v.encode()) for k,v in files.items()},bootstrap=sha(worker.encode()),submit=sha(Path(__file__).read_bytes()),
        input_hashes=[r['sha256'] for r in prior['inputs']],post={k:v[1] for k,v in post.items()},budget_usd=.20)
    put(new+'spec.json',enc(descriptor))
    obj=dict(freeze=sha(enc(descriptor)),worker=worker,files=files,modules=modules,runtime=rt,links=links,
             input=inputs,packets=pkg['packets'],post=post,out={name:[sig(new+name,True),sig(new+name)] for name in names},state=sig(new+'state',True))
    content=zlib.compress(enc(obj),9)
    key=base+'temporary/'+tag+'-'+sha(content)[:16]
    put(key,content)
    st=dict(key=key,digest=sha(content),freeze=obj['freeze'],created=time.time())
    Path(tag+'.staged').write_bytes(enc(st))
    print('staged',obj['freeze'],flush=True)
if __name__=='__main__':
    tag='angles27a'
    assert 2100*(.28+80*.10/730)/3600<.20
    stage(tag)
    launch(tag)
