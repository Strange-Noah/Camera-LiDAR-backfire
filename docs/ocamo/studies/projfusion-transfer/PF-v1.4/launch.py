"""Build a single encrypted delivery using an authenticated private R2 object.
Only the pod bootstrap receives its ephemeral signed URL. No account key or Test data.
"""
from packctl import *
from poll import acquire,existing,view
import re
def bundle(tag,ptag):
    files={};modules=[]
    for d,items in [('v12',['pf_backend.py','batch.py','check_gpu.py']),('v13',['scene.py','online13.py','transport.py']),('pf14',['fast.py','pipeline.py','stress.py'])]:
        for n in items:files[n]=Path(d,n).read_text();modules.append(n)
    for n in ('environment.json','prepare_offline.py','restore_runtime.py'):files[n]=Path('v12',n).read_text()
    for n in ('requirements-target.txt','artifacts.json'):files[n]=Path(n).read_text()
    worker=Path('pf14/worker.py').read_text()
    a=json.loads(files['artifacts.json'])
    rt=json.load(open('v12/registry.json'))['cuda']
    prefix=base+tag+'/'
    packprefix=base+ptag+'/'
    assert not s.list_objects_v2(Bucket=B,Prefix=prefix,MaxKeys=1)['KeyCount']
    links={k:sign(a['root'].split(B+'/')[1]+k) for k in a['objects']}
    links['runtime.tar.gz']=sign(rt['key'])
    packet=None;private=None
    if s.list_objects_v2(Bucket=B,Prefix=packprefix+'report',MaxKeys=1)['KeyCount']:
        spec=json.loads(get(packprefix+'spec.json'))
        rep=json.loads(get(packprefix+'report'))
        assert rep['verified'] and rep['freeze']==sha(enc(spec))
        packet=rep['packets']
        assert all(s.head_object(Bucket=B,Key=packprefix+'input'+str(i))['ContentLength']==r['bytes'] for i,r in enumerate(packet))
    else:
        spec,src,e=prep(ptag)
        put(packprefix+'spec.json',enc(spec))
        private=(src,e)
    inputs=[sign(packprefix+'input'+str(i)) for i in range(2)]
    out={k:[sign(prefix+k,True),sign(prefix+k)] for k in ('rows0.gz','rows1.gz','receipt0','receipt1','telemetry','done')}
    spec=dict(usage='dev smoke + stress. No TEST inference',tag=tag,pack=ptag,inputs=spec,
        dependencies={k:sha(v.encode()) for k,v in files.items()},bootstrap=sha(worker.encode()),
        control={p.name:sha(p.read_bytes()) for p in sorted(Path('pf14').glob('*.py'))},
        cuda=rt['sha256'],target='sm89',numerics=[1e-5,1e-6],batches=[96,24,1])
    put(prefix+'spec.json',enc(spec))
    obj=dict(freeze=sha(enc(spec)),worker=worker,files=files,modules=modules,runtime=rt,links=links,private_pack=private,
             input=inputs,packets=packet,out=out,state=sign(prefix+'state',True))
    content=zlib.compress(enc(obj),9)
    # Transient signed grants are never put in a research deliverable.
    key=base+'temporary/'+tag+'-'+sha(content)[:16]
    put(key,content)
    return key,sha(content),obj['freeze']
def status(tag):
    def one(k):
        try:
            rec=json.loads(get(base+tag+'/'+k))
            if k=='done' or k=='state':return rec
        except s.exceptions.NoSuchKey:return None
    result=one('done') or one('state')
    print(str(result)[:2600])
def run():
    tag=sys.argv[1]
    assert re.fullmatch('[a-z0-9-]+',tag)
    op=sys.argv[2]
    name='pf14-dev-'+tag
    if op=='status':status(tag);return
    if op=='pods':print([view(p) for p in existing(name)]);return
    if op=='stage':
        key,digest,freeze=bundle(tag,sys.argv[3])
        Path(tag+'.staged').write_bytes(enc(dict(key=key,digest=digest,freeze=freeze,created=time.time())))
        print('STAGED',freeze);return
    if op in ['poll-ada','poll-ada-or-4090']:
        st=json.load(open(tag+'.staged'))
        assert time.time()-st['created']<650 and sha(get(st['key']))==st['digest']
        lock=base+tag+'/claim.json'
        put(lock,enc(dict(freeze=st['freeze'],mode=op,created=time.time())))
        p=acquire(name,sign(st['key'],ttl=2100),st['digest'],op=='poll-ada-or-4090')
        put(base+tag+'/created.json',enc(dict(data=view(p),pod_id=p['id'])))
        return
    raise ValueError('operation')
if __name__=='__main__':run()
