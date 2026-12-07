from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,json,os,subprocess,sys,time

root=Path(__file__).parent
module=sys.argv[1] if sys.argv[1:2]==['iii'] else 'ii'
tracks=list(map(int,sys.argv[2:] if module=='iii' else sys.argv[1:]))
assert 1<=len(tracks)<=8 and len(set(tracks))==len(tracks) and all(0<i<108 for i in tracks)
group=root/f'formal-{module}-groups'/f'group-{tracks[0]:03}-{tracks[-1]:03}'
for name in ('kernel','grant','grant-readback','individual'):
    (group/name).mkdir(parents=True,exist_ok=True,mode=0o700)
def prepare(track):
    folder=group/'individual'/str(track)
    lease=5400 if module=='iii' and len(tracks)<=4 else (max(14400,len(tracks)*2490+2880) if module=='ii' else 14400)
    env=dict(os.environ,OCAMO_TRACK_DIRECTORY=str(folder),OCAMO_LEASE=str(lease),OCAMO_TRACK_LIMIT='1500')
    subprocess.run([sys.executable,str(root/f'prepare_formal_{module}.py'),str(track)],env=env,check=True,stdout=subprocess.DEVNULL)
    grant=folder/'grant/ocamo-grants.json'
    job=json.loads(grant.read_bytes())
    grant.unlink()
    return job,json.loads((folder/'public.json').read_bytes())
with ThreadPoolExecutor(3) as pool:
    jobs,rows=map(list,zip(*pool.map(prepare,tracks)))
batch=f'ocamo-iv-{module}-group-{tracks[0]:03}-{tracks[-1]:03}-{int(time.time())}'
assert len({j['freeze_sha256'] for j in jobs})==1
dataset='mathewzhou/'+batch+'-grant'
slug=rows[0]['notebook']
lane=os.environ.get('OCAMO_BATCH_LANE','primary')
assert lane in ('primary','2','3') or (lane=='4' and module=='iii')
if lane!='primary':
    slug+='-lane-'+lane
def sha(data):return hashlib.sha256(data).hexdigest()
auth=json.dumps({'id':batch,'jobs':jobs},separators=(',',':')).encode()
notebook=json.loads((group/'individual'/str(tracks[0])/'kernel/qualification.ipynb').read_bytes())
runner=notebook['cells'][0]['source'].split('\n',2)[2]
for old,new in (
    ("f,=Path('/kaggle/input').rglob('ocamo-grants.json')","f=Path(os.environ['OCAMO_TRACK_GRANT'])"),
    ('digest(raw)==GRANT_SHA',"digest(raw)==os.environ['OCAMO_TRACK_GRANT_SHA']"),
    ("grant['id']==BATCH_ID","grant['id']==os.environ['OCAMO_TRACK_BATCH']"),
):
    assert runner.count(old)==1
    runner=runner.replace(old,new)
runner="""import resource,shutil
from pathlib import Path

def execution_environment(scratch):
    try:
        cpuinfo=Path('/proc/cpuinfo').read_text().splitlines()
    except OSError:
        cpuinfo=[]
    return {'cpu_model':next((row.split(':',1)[1].strip() for row in cpuinfo if row.startswith('model name')),None),
            'logical_cpu_available':len(os.sched_getaffinity(0)),
            'scratch_backing_filesystem_free_bytes':shutil.disk_usage(scratch).free,
            'cpu_affinity':sorted(os.sched_getaffinity(0)),
            'threads':{key:os.environ[key] for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
            'cpu_cgroup_quota':Path('/sys/fs/cgroup/cpu.max').read_text().strip()
                 if Path('/sys/fs/cgroup/cpu.max').is_file() else None,
            'cgroup_memory_peak':Path('/sys/fs/cgroup/memory.peak').read_text().strip()
                 if Path('/sys/fs/cgroup/memory.peak').is_file() else None}

"""+runner
runner=runner.replace("receipt['artifacts'][task]=put(task,", "upload_start=time.monotonic()\n            receipt['artifacts'][task]=put(task,")
runner=runner.replace("            seen[task]='UPLOADED'", "            upload_times.append(time.monotonic()-upload_start)\n            seen[task]='UPLOADED'")
runner=runner.replace("        start=time.monotonic()", "        start=time.monotonic(); upload_times=[]")
runner=runner.replace("    data=encode(receipt)", "    try:\n        receipt['environment']=execution_environment(scratch)\n    except OSError:\n        receipt['environment']=None\n    receipt['peak_process_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024\n    receipt['worker_seconds']=time.time()-deadline+grant['duration']\n    receipt['artifact_upload_seconds']=sum(locals().get('upload_times',[]))\n    data=encode(receipt)")
if module=='ii':
    marker="        seen={t:'PENDING' for t in grant['tasks']}"
    assert runner.count(marker)==1
    runner=runner.replace(marker,'''        hardware={'track':grant['track'],'freeze_sha256':grant['freeze_sha256'],'module':grant['module'],
                  'environment':execution_environment(scratch)}
        receipt['hardware_readback']=put('EXECUTION_ENVIRONMENT.json',encode(hardware))
'''+marker)
compile(runner,'track.py','exec')
wrapper="""
import hashlib,json,os,subprocess,sys,tempfile,time
from pathlib import Path
grant,=Path('/kaggle/input').rglob('ocamo-grants.json')
raw=grant.read_bytes()
assert hashlib.sha256(raw).hexdigest()==GROUP_SHA
group=json.loads(raw)
assert group['id']==GROUP_ID
Path('/kaggle/temp').mkdir(exist_ok=True)
failed=[]
with tempfile.TemporaryDirectory(dir='/kaggle/temp',prefix='ocamo-ii-group-') as tmp:
    folder=Path(tmp)
    runner=folder/'runner.py'; runner.write_text(RUNNER)
    for job in group['jobs']:
        if time.time()+job['duration']+180>=job['expiry']:
            raise RuntimeError('Insufficient short-lived authorization for next trajectory')
        data=json.dumps(job,separators=(',',':')).encode()
        grant=folder/'grant.json'; grant.write_bytes(data)
        env=dict(os.environ,OCAMO_TRACK_GRANT=str(grant),
            OCAMO_TRACK_GRANT_SHA=hashlib.sha256(data).hexdigest(),OCAMO_TRACK_BATCH=job['id'])
        try:
            code=subprocess.run([sys.executable,str(runner)],env=env,timeout=job['duration']+90).returncode
        except subprocess.TimeoutExpired:
            code=124
        print(job['module'],'trajectory',job['track'],'exit',code,flush=True)
        if code:failed.append(job['track'])
if failed:raise RuntimeError(f'Trajectories requiring recovery: {failed}')
"""
source=f'GROUP_ID={batch!r}\nGROUP_SHA={sha(auth)!r}\nRUNNER={runner!r}\n'+wrapper
compile(source,'group.py','exec')
metadata=json.loads((group/'individual'/str(tracks[0])/'kernel/kernel-metadata.json').read_bytes())
metadata['dataset_sources']=[dataset]
metadata['id']=slug
if lane!='primary':metadata['title']+=' Lane '+lane
assert metadata['is_private'] and not metadata['enable_gpu'] and not metadata['enable_tpu']
(group/'kernel/kernel-metadata.json').write_text(json.dumps(metadata))
(group/'kernel/qualification.ipynb').write_text(json.dumps({'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3'}},'cells':[{'id':'formal-ii-group','cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':source}]}))
(group/'grant/ocamo-grants.json').write_bytes(auth)
(group/'grant/dataset-metadata.json').write_text(json.dumps({'id':dataset,'title':batch+' grant','licenses':[{'name':'other'}]}))
(group/'public.json').write_text(json.dumps({'id':batch,'dataset':dataset,'notebook':slug,'tracks':rows,'module':f'MODULE_{module.upper()}','expiry':min(j['expiry'] for j in jobs),'freeze':rows[0]['freeze'],'transport_sha256':sha(source.encode())}))
print(group)
