"""Private CPU controller. Run with PYTHONPATH pointing to the pinned V0.1."""
import json,os,time,base64,hashlib,re,sys,zlib,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
os.environ["AWS_EC2_METADATA_DISABLED"]="true"
from cloudio import digest,enc,ensure
from prepare_v import CAM
root=Path(__file__).parent.resolve()
base='projects/ocamo/geometric-voting/V0.2/138/'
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
    ensure(re.fullmatch(r'v02-[a-z0-9-]{2,34}',tag),'tag')
    return base+tag+'/'

import csv
import control as old
from panel import blind,key,perturbation
import numpy as np
from handoff import terminal
P0='v01-p0-1228a'
FRONT='v01-front-1228a'
def history(tag,path):
    with open(root.parent/'V0.1'/'objects.tsv') as f:
        r,=[x for x in csv.reader(f,delimiter='\t') if x[:2]==[tag,path]]
    return dict(key=old.ref(tag)+path,sha256=r[3],bytes=int(r[2]))
def read_old(tag):
    d=history(tag,'receipt.json')
    return json.loads(get(d['key'],d['sha256']))
def sign(k,w=False,interval='',sha=''):
    allowed=(k.startswith(prefix) if w else k.startswith(base) or k.startswith(old.base) or k.startswith(archive) or k.startswith('projects/ocamo/nuscenes/full-v1/'))
    ensure(allowed and '..' not in k and 'test' not in k.lower(),'capability')
    ensure(k.startswith(prefix) or (not w and len(sha)==64),'pin')
    args=dict(Bucket=B,Key=k)
    if interval:args['Range']=interval
    return [s.generate_presigned_url('put_object' if w else 'get_object',Params=args,ExpiresIn=ttl),sha,interval]
def read(o):
    if 'parts' not in o:return sign(o['key'],sha=o['sha256'])
    return [[sign(o['key']+f'.part{i:03d}',sha=p['sha256']) for i,p in enumerate(o['parts'])],o['sha256'],'pieces']
def sensor(o):
    ensure(o['key'].startswith(archive+'objects/') and o['key'].endswith('.tar') and o['offset']>=0 and 0<o['bytes']<2**21,'sensor range')
    return sign(o['key'],interval='bytes=%d-%d'%(o['offset'],o['offset']+o['bytes']-1),sha=o['sha256'])
def out(name):return [sign(prefix+name,True),sign(prefix+name)]
def accepted(tag):
    p=ref(tag);d=json.loads(get(p+'accepted.json'))
    ensure(d['provider']=='COMPLETE' and d['retired'] and d['revision']==os.environ['OCAMO_REVISION'],'acceptance')
    r=json.loads(get(p+'receipt.json',d['receipt']))
    ensure(r['spec']==digest(get(p+'spec.json')),'manifest')
    return r

def dep(tag):return tag.rsplit('-',1)[-1]
def pressure(stage,i,suffix):
    probe=accepted('v02-probe-'+suffix)
    ensure(probe['smoke'] and i in (0,1),'smoke')
    if i:accepted('v02-replay0-'+suffix)
    rec=read_old(P0)['selected'][i]
    ensure(len(rec['packets'])==40,'packet')
    if stage=='front':
        old.s=s;old.B=B
        _,_,images=old.development()
        data=[images[rec['id'],cam] for cam in CAM]+[rec['keys']]
        return dict(mode='front',sources=[[sensor(x) for x in row] for row in data],n=40,
            old=[read(history(FRONT,'front/%d/%d.npz.zst'%(i,k))) for k in range(7)],
            dest=[out(f'front/{k}.bin') for k in range(7)])
    ftag=f'v02-front{i}-'+suffix
    f=accepted(ftag)
    ensure(f['old_compared'] and len(f['blobs'])==7,'cached front')
    front={str(k):sign(ref(ftag)+f'front/{k}.bin',sha=v['blob']['sha256']) for k,v in enumerate(f['blobs'])}
    previous=f'v02-pressure{i}-'+suffix
    prior={x['uid']:x for x in accepted(previous)['reports']} if stage=='replay' else {}
    tasks=[]
    for k,ch in enumerate(CAM):
        order=sorted(range(14),key=lambda j:digest(enc([rec['id'],k,j])))
        for local,j in enumerate(order):
            uid=key('episode',rec['id'],ch,j)
            anchor=blind(rec['poses'][ch],[r[k] for r in rec['packets']],perturbation(j,rec['Q'][ch]))
            task=dict(uid=uid,camera=k,anchor=anchor,observation=key('obs',rec['id'],ch),journal=out('journal/'+uid+'.json'))
            if stage=='replay':
                task.update(blob=sign(ref(previous)+'episodes/'+uid+'.bin',sha=prior[uid]['sha256']),trace=prior[uid]['trace'])
            else:task['out']=out('episodes/'+uid+'.bin')
            task['legacy']=read(history(f'v01-cpu{i}-1228a','episodes/%03d.parquet'%(14*k+local)))
            tasks.append(task)
    return dict(mode=stage,n=40,front=front,tasks=tasks)
OLD='cloudio prepare_v features engine propose bench qa frontjob'.split()
NEW='selftest panel queries weak_reference expanded supplement fusion solver private_worker population archive_cpu judge salvage'.split()
def modules():
    files={n+'.py':root.parent/'V0.1'/(n+'.py') for n in OLD}
    files.update({n+'.py':root/(n+'.py') for n in NEW})
    files.update({'arc.cpp':root/'arc.cpp','tally.cpp':root.parent/'V0.1'/'tally.cpp'})
    return {n:p.read_text() for n,p in files.items()}
def submit(tag,job,seconds,execute):
    ensure(prefix==ref(tag),'unique path')
    job.update(heartbeat=sign(prefix+'heartbeat.json',True),receipt=out('receipt.json'))
    if job['mode']=='coverage':
        src={k:v for k,v in modules().items() if k in ('cloudio.py','panel.py','prepare_v.py','population.py')}
        for name in ('inventory_check.py','admission.py'):src[name]=(root/name).read_text()
    else:src=modules()
    for k,v in src.items():
        if k.endswith('.py'):compile(v,k,'exec')
    hashes={k:digest(v.encode()) for k,v in src.items()}
    job['modules']=hashes
    expected=enc(dict(episodes=[t['uid'] for t in job.get('tasks',[])],n=job.get('n')))
    spec=dict(expected=digest(expected),modules=hashes,scope=job['mode'],seconds=seconds,abc=abc,control=control_sha,
        code=digest(Path(__file__).read_bytes()),parent=os.environ['OCAMO_REVISION'],tag=tag)
    job['spec']=digest(enc(spec))
    grant=zlib.compress(enc(job),9)
    bundle=zlib.compress(enc(src),9)
    prog="""import base64,zlib,json,sys,tempfile,os
from pathlib import Path
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
 os.environ[key]='1'
sys.dont_write_bytecode=True
with tempfile.TemporaryDirectory() as d:
 Path(d,'cloudio.py').write_text(%r)
 sys.path.insert(0,d)
 import cloudio
 src=json.loads(zlib.decompress(cloudio.fetch(%r)))
 for name,v in src.items():
  cloudio.ensure(Path(name).name==name,'module basename')
  Path(d,name).write_text(v)
 job=json.loads(zlib.decompress(cloudio.fetch(%r)))
 for n,h in job['modules'].items():cloudio.ensure(cloudio.digest(Path(d,n).read_bytes())==h,'module')
 import %s as private_worker
 private_worker.run(job)
"""%(src['cloudio.py'],sign(prefix+'source.json.z',sha=digest(bundle)),sign(prefix+'temporary.grant',sha=digest(grant)),'inventory_check' if job['mode']=='coverage' else 'private_worker')
    compile(prog,'bootstrap.py','exec')
    print('staging',tag,len(prog),len(grant),job['spec'],flush=True)
    if not execute:return
    ensure(not s.list_objects_v2(Bucket=B,Prefix=prefix,MaxKeys=1)['KeyCount'],'claim exists')
    put(prefix+'spec.json',enc(spec))
    put(prefix+'expected.json',expected)
    put(prefix+'source.json.z',bundle)
    put(prefix+'temporary.grant',grant)
    res=subprocess.run([os.environ['KAGGLE_PYTHON'],str(root/'send_cpu.py'),tag,str(seconds)],input=prog.encode(),capture_output=True)
    if res.returncode:raise RuntimeError('check exact remote slug before retry: '+str(res.returncode))
    print('private CPU submission',res.stdout.decode()[:154])

def exists(k):
    return any(x['Key']==k for x in s.list_objects_v2(Bucket=B,Prefix=k,MaxKeys=1).get('Contents',[]))
def inspect(tag,retire=False):
    p=ref(tag)
    if exists(p+'accepted.json'):
        a=accepted(tag);print('accepted',tag,len(a.get('reports',[])));return True
    if not exists(p+'spec.json'):return None
    state=terminal(tag)
    pulse=json.loads(get(p+'heartbeat.json')) if exists(p+'heartbeat.json') else {}
    print(tag,state,pulse,flush=True)
    if state in ('RUNNING','QUEUED','PENDING'):return False
    ensure(state in ('COMPLETE','ERROR','CANCELLED','CANCELED'),'provider status')
    if retire and exists(p+'temporary.grant'):
        s.delete_object(Bucket=B,Key=p+'temporary.grant')
        ensure(not exists(p+'temporary.grant'),'grant cleanup')
    ensure(state=='COMPLETE' and pulse.get('phase')=='ok','terminal failure')
    r=json.loads(get(p+'receipt.json',pulse['sha256']))
    spec=json.loads(get(p+'spec.json'))
    ensure(digest(enc(spec))==r['spec'] and spec['parent']==os.environ['OCAMO_REVISION'],'version')
    expected=json.loads(get(p+'expected.json',spec['expected']))
    if 'reports' in r:
        sizes={}
        if any('parts' in x for x in r['reports']):
            for page in s.get_paginator('list_objects_v2').paginate(Bucket=B,Prefix=p+'episodes/'):
                sizes.update({x['Key']:x['Size'] for x in page.get('Contents',[])})
        u={v['uid'] for v in r['reports']}
        ensure(len(u)==len(r['reports']) and u==set(r['proof'])==set(expected['episodes']),'count')
        def verify(x):
            j=json.loads(get(p+'journal/'+x['uid']+'.json',x['journal']['sha256']))
            ensure(all(j[k]==x[k] for k in ('uid','sha256','states','bytes','trace')),'journal')
            ensure(r['proof'][j['uid']]==j['sha256'] and j['states']==expected['n']*8,'readback')
            ensure(j['spec']==r['spec'],'journal binding')
            if 'parts' in x:
                key=p+'episodes/'+j['uid']+'.bin'
                meta=json.loads(get(key,x['index']['sha256']))
                ensure(all(meta[k]==x[k]==j[k] for k in ('parts','bytes','sha256')) and j['index']==x['index'],'parts manifest')
                ensure(sum(q['bytes'] for q in x['parts'])==j['bytes'] and all(
                    sizes[key+f'.part{i:03d}']==q['bytes'] for i,q in enumerate(x['parts'])),'part sizes')
            elif spec['scope']!='replay':
                ensure(s.head_object(Bucket=B,Key=p+'episodes/'+j['uid']+'.bin')['ContentLength']==j['bytes'],'bytes')
        with ThreadPoolExecutor(6) as pool:list(pool.map(verify,r['reports']))
    if retire:
        put(p+'accepted.json',enc(dict(provider=state,retired=True,revision=spec['parent'],receipt=pulse['sha256'])))
        return True
    return False

def launch(tag,stage,i,suffix):
    global prefix,ttl
    prefix=ref(tag);seconds={'probe':900,'front':5400,'pressure':40500,'replay':40500}[stage];ttl=seconds+1500
    job=dict(mode='probe') if stage=='probe' else pressure(stage,i,suffix)
    submit(tag,job,seconds,True)
def main():
    run,suffix=sys.argv[1:3]
    ensure(run in ('status','chain','next') and re.fullmatch('[a-z0-9]{2,12}',suffix),'command')
    ensure(re.fullmatch('[a-f0-9]{40}',os.environ['OCAMO_REVISION']),'fixed SHA')
    connect()
    sequence=[('probe',None)]+[(k,i) for i in range(2) for k in ('front','pressure','replay')]
    for stage,i in sequence:
        tag='v02-'+stage+('' if i is None else str(i))+'-'+suffix
        while True:
            state=inspect(tag,run!='status')
            if state:break
            if run=='status':return
            if state is None:launch(tag,stage,i,suffix)
            if run=='next':return
            time.sleep(45)
    print('two private CPU handoffs accepted')
if __name__=='__main__':main()
