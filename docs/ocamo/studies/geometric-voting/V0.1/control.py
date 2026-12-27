"""Host controls private Kaggle CPU pressure only. Never returns a presigned URL on stdout."""
import json,os,time,base64,hashlib,re,sys,zlib,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
os.environ["AWS_EC2_METADATA_DISABLED"]="true"
from cloudio import digest,enc,ensure
from prepare_v import CAM
root=Path(__file__).parent.resolve()
base='projects/ocamo/geometric-voting/V0.1/pressure/'
archive='archives/runpod/p6vb29fmlu/e6457c4d9a5c0777dafa/'
control_sha='bdb0f20f5ff1a63f4f4939f53088ae39b6350b160996fde426ef8a7c8f4a6d3f'
abc='6ea8cb8933a1ae7985036c8e6bfa8f61c36c856dc9f32d74b783fee9b3c00e31'
def connect():
    import boto3
    from botocore.config import Config
    global s,B
    B=os.environ['OCAMO_BUCKET']
    ensure(B=='ocamo-research','bucket')
    s=boto3.Session(profile_name='r2-ocamo').client('s3',endpoint_url=os.environ['OCAMO_ENDPOINT'],region_name='auto',
      config=Config(signature_version='s3v4',s3={'addressing_style':'path'},retries={'max_attempts':3}))
def get(k,sha=None):
    v=s.get_object(Bucket=B,Key=k)['Body'].read()
    if sha:ensure(digest(v)==sha,'control hash')
    return v
def put(k,data):
    ensure(k.startswith(base),'write prefix')
    s.put_object(Bucket=B,Key=k,Body=data,IfNoneMatch='*')
    ensure(get(k)==data,'put check')
def ref(tag):
    ensure(re.fullmatch(r'v01-[a-z0-9-]{2,34}',tag),'tag')
    return base+tag+'/'
def sign(key,w=False,interval='',sha=''):
    ensure(key.startswith(prefix) or (not w and (key.startswith(archive) or (len(sha)==64 and re.fullmatch(re.escape(ref('v01-front-1228a'))+r'front/[01]/[0-6]\.npz\.zst',key)))),'link scope')
    args=dict(Bucket=B,Key=key)
    if interval:args['Range']=interval
    return [s.generate_presigned_url('put_object' if w else 'get_object',Params=args,ExpiresIn=ttl),sha,interval]
def source(obj):
    a=obj.get('offset',None);it='' if a is None else 'bytes=%d-%d'%(a,a+obj['bytes']-1)
    ensure(it or obj['key']==archive+'objects/00602-7c7c2823d205.blob' or obj['key'].startswith(archive+'members/'),'no full sensor objects')
    return sign(obj['key'],interval=it,sha=obj['sha256'])
def out(name):
    return [sign(prefix+name,True),sign(prefix+name)]
def development():
    a=json.loads(get('projects/ocamo/sparse-geometric-response/ABC-v1.1/REGISTRATION_6ea8cb8933a1.json',abc))
    groups={};geometry={};images={}
    for i in a['config']['fit']:
        ensure(i in range(72),'fit only')
        p,links=a['inputs'][str(i)]
        tr=p['track'];scene=tr['scene'];ch=tr['camera']
        ensure(tr['partition']=='train','fit')
        key=digest(('OExCa_Vote_v0.1|'+scene).encode())
        t=groups.setdefault(scene,dict(id=key,tokens=tr['tokens'],by_cam={}))
        ensure(t['tokens']==tr['tokens'] and len(t['tokens'])==40 and ch not in t['by_cam'],'fit identity')
        gid=links['geometry']['sha256'];geometry[gid]=links['geometry']
        t['by_cam'][ch]=dict(geo_id=gid,K=p['K'])
        images[key,ch]=[links['im'+str(i)] for i in range(40)]
    ensure(len(groups)==12 and all(set(t['by_cam'])==set(CAM) for t in groups.values()),'population')
    return groups,geometry,images
def prepare_job():
    groups,geometry,_=development()
    idx=json.loads(get(archive+'control/assets-index-v2.json',control_sha))['objects']
    return dict(mode='prepare',tracks=groups,ordered_fit=sorted(groups,key=lambda k:groups[k]['id']),
        geometry={k:source(v) for k,v in geometry.items()},
        metadata=source(idx[602]['object']),
        lidar_index=[[idx[i]['object']['key'],idx[i]['object']['bytes'],source(idx[i]['members'])] for i in range(645,653)])
def receipt(tag):
    p=ref(tag);status=json.loads(get(p+'heartbeat.json'))
    ensure(status['phase']=='ok','not complete')
    return json.loads(get(p+'receipt.json',status['sha256']))
def front_job(prep):
    data=receipt(prep)
    gs,_,images=development()
    ensure(len(data['selected'])==2,'two fit')
    inputs=[];outs=[]
    for j,t in enumerate(data['selected']):
        sources=[images[t['id'],ch] for ch in CAM]+[t['keys']]
        ensure(all(len(items)==40 and all(o['offset']>=0 and 0<o['bytes']<2**21 and o['key'].endswith('.tar') for o in items) for items in sources),'sensor ranges')
        inputs.append([[source(obj) for obj in items] for items in sources])
        outs.append([out('front/%d/%d.npz.zst'%(j,k)) for k in range(7)])
    return dict(mode='front',sources=inputs,dest=outs)
def submit(tag,job,seconds,files,execute):
    ensure(prefix==ref(tag),'unique path')
    job.update(heartbeat=sign(prefix+'heartbeat.json',True),receipt=out('receipt.json'))
    src={name:(root/name).read_text() for name in files}
    for k,v in src.items():
        if k.endswith('.py'):compile(v,k,'exec')
    hashes={k:digest(v.encode()) for k,v in src.items()}
    job['modules']=hashes
    spec=dict(modules=hashes,scope=job['mode'],seconds=seconds,abc=abc,control=control_sha,
        code=digest(Path(__file__).read_bytes()),parent=os.environ.get('OCAMO_REVISION','staging'),tag=tag)
    job['spec']=digest(enc(spec))
    grant=zlib.compress(enc(job),9)
    bundle=base64.b64encode(zlib.compress(enc(src),9))
    prog="""import base64,zlib,json,sys,tempfile,os
from pathlib import Path
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
 os.environ[key]='1'
sys.dont_write_bytecode=True
with tempfile.TemporaryDirectory() as d:
 for name,v in json.loads(zlib.decompress(base64.b64decode(%r))).items():
  Path(d,name).write_text(v)
 sys.path.insert(0,d)
 import cloudio
 job=json.loads(zlib.decompress(cloudio.fetch(%r)))
 for n,h in job['modules'].items():cloudio.ensure(cloudio.digest(Path(d,n).read_bytes())==h,'module')
 cloudio.run(job)
"""%(bundle,sign(prefix+'temporary.grant',sha=digest(grant)))
    compile(prog,'bootstrap.py','exec')
    print('staging',tag,len(prog),len(grant),job['spec'],flush=True)
    if not execute:return
    ensure(not s.list_objects_v2(Bucket=B,Prefix=prefix,MaxKeys=1)['KeyCount'],'claim exists')
    put(prefix+'spec.json',enc(spec))
    put(prefix+'source.json.z',zlib.compress(enc(src)))
    put(prefix+'temporary.grant',grant)
    res=subprocess.run([os.environ['KAGGLE_PYTHON'],str(root/'submit_cpu.py'),tag,str(seconds)],input=prog.encode(),capture_output=True)
    if res.returncode:raise RuntimeError('check exact remote slug before retry: '+str(res.returncode))
    print('private CPU submission',res.stdout.decode()[:154])
def main(args):
    global prefix,ttl
    connect();command,tag=args[:2];prefix=ref(tag);ttl=3600
    if command=='status':
        try:
            print(get(prefix+'heartbeat.json').decode()[:640])
        except s.exceptions.NoSuchKey:print('no heartbeat')
    elif command=='retire':
        # Use only after external terminal acknowledgement. Only deletes the ephemeral task capability.
        ensure(json.loads(get(prefix+'heartbeat.json'))['phase'] in ['ok','failed'],'terminal')
        ensure(args[2:]==['--terminal-confirmed'],'termination required')
        s.delete_object(Bucket=B,Key=prefix+'temporary.grant')
        ensure(s.list_objects_v2(Bucket=B,Prefix=prefix+'temporary.grant')['KeyCount']==0,'retire')
        print('grant removed')
    elif command in ('press','verify'):
        import pressure_host as ph
        c=sys.modules[__name__]
        if command=='verify':
            ph.verify(c,tag)
        else:
            ttl=12600
            submit(tag,ph.compile_tasks(c,tag,int(args[2])),10800,ph.FILES,'--launch' in args)
    elif command=='front':
        ttl=6900
        submit(tag,front_job(args[2]),6000,['frontjob.py','features.py','cloudio.py'],'--launch' in args)
    elif command=='prepare':
        submit(tag,prepare_job(),1800,['prepare_v.py','cloudio.py'],'--launch' in args)
    elif command=='review-prep':
        a=receipt(tag)
        print('logs',a['different_logs'],[(len(x['keys']),len(x['packets']),x['max_projection_chain_error']) for x in a['selected']])
    else: raise ValueError('command')
if __name__=='__main__':main(sys.argv[1:])

