from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,json,os,sys,time,subprocess
d=Path(__file__).parent
os.umask(0o077)
tracks=[int(x) for x in sys.argv[1:]]
assert len(tracks)==len(set(tracks)) and 1<=len(tracks)<=12 and all(0<t<108 for t in tracks)
root=d/'formal-groups'/f'group-{tracks[0]:03}-{tracks[-1]:03}'
for name in ('grant','kernel','grant-readback','individual'):(root/name).mkdir(parents=True,exist_ok=True)
prepare=(d/'prepare_formal_i.py').read_text().replace("out=d/'formal'","out=Path(os.environ['OCAMO_TRACK_DIRECTORY'])").replace('duration=1500;lease=3600','duration=1500;lease=7800')
temp=d/'group_track_prepare.py';temp.write_text(prepare)
def make(track):
 path=root/'individual'/str(track)
 subprocess.run([sys.executable,str(temp),str(track)], check=True,env=dict(os.environ,OCAMO_TRACK_DIRECTORY=str(path)),stdout=subprocess.DEVNULL)
 payload=json.loads((path/'grant/ocamo-grants.json').read_bytes())
 (path/'grant/ocamo-grants.json').unlink()
 return payload,json.loads((path/'public.json').read_bytes())
with ThreadPoolExecutor(3) as pool:prepared=list(pool.map(make,tracks))
jobs,public=map(list,zip(*prepared))
batch='ocamo-iv-group-'+str(int(time.time()))
freeze=public[0]['freeze']
assert all(x['freeze']==freeze for x in public)
patch=(d/'formal_patch.py').read_text()
boot=(d/'run_formal_boot.py').read_text()
def edit(src,old,new):
 assert src.count(old)==1,old
 return src.replace(old,new)
boot=edit(boot,"secret=list(pathlib.Path('/kaggle/input').rglob('ocamo-grants.json'))","secret=[pathlib.Path(os.environ['OCAMO_TRACK_GRANT'])]")
boot=edit(boot,"assert digest(raw)==GRANT_SHA","assert digest(raw)==os.environ['OCAMO_TRACK_GRANT_SHA']")
boot=edit(boot,"assert g['id']==BATCH_ID","assert g['id']==os.environ['OCAMO_TRACK_BATCH']")
boot='import resource,shutil\n'+boot
boot=edit(boot,"    for item in required:", "    began_upload=time.monotonic()\n    for item in required:")
boot=edit(boot,"    state['status']='MODULE_I_TRACK_UPLOAD_COMPLETE'", "    state['artifact_upload_seconds']=time.monotonic()-began_upload\n    state['scratch_free_bytes_at_upload']=shutil.disk_usage(tmp).free\n    state['status']='MODULE_I_TRACK_UPLOAD_COMPLETE'")
boot=edit(boot," raw=encode(state)"," state['peak_process_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024\n state['worker_seconds']=time.time()-limit+g['duration']\n raw=encode(state)")
boot=edit(boot,'def restore(ref,target):','def download(ref,target):')
boot=edit(boot,'def put(key,data):','''def restore(ref,target):
 cache=pathlib.Path(os.environ['OCAMO_CHECKED_CACHE'])/ref['sha256']
 if not cache.exists():
    n,spent=download(ref,cache)
 else:
    n,spent=cache.stat().st_size,0.0
    assert n==ref['bytes']
 target.parent.mkdir(parents=True,exist_ok=True)
 os.link(cache,target)
 return n,spent
def put(key,data):''')
wrapper="""import hashlib,json,os,subprocess,sys,tempfile,time
from pathlib import Path
p,=Path('/kaggle/input').rglob('ocamo-grants.json')
raw=p.read_bytes()
assert hashlib.sha256(raw).hexdigest()==GROUP_SHA
group=json.loads(raw)
assert group['id']==GROUP_ID and all(j['freeze_sha256']==group['freeze'] for j in group['jobs'])
Path('/kaggle/temp').mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir='/kaggle/temp',prefix='ocamo-group-') as tmp:
 root=Path(tmp)
 runner=root/'runner.py'; runner.write_text(RUNNER)
 cache=root/'checked';cache.mkdir()
 for j in group['jobs']:
    if time.time()+j['duration']+180>=j['expiry']:break
    data=json.dumps(j,separators=(',',':')).encode()
    grant=root/'track.json';grant.write_bytes(data)
    env=dict(os.environ,OCAMO_TRACK_GRANT=str(grant),OCAMO_TRACK_GRANT_SHA=hashlib.sha256(data).hexdigest(),
             OCAMO_TRACK_BATCH=j['id'],OCAMO_CHECKED_CACHE=str(cache))
    result=subprocess.run([sys.executable,str(runner)],env=env,timeout=j['duration']+90)
    print('Formal Module I track',j['track'],'process exit',result.returncode,flush=True)
    if result.returncode:raise RuntimeError(f"Formal track {j['track']} failed")
"""
auth=json.dumps({'id':batch,'jobs':jobs,'freeze':freeze['sha256']},separators=(',',':')).encode()
sha=lambda a:hashlib.sha256(a).hexdigest()
runner_source='FORMAL_PATCH='+repr(patch)+'\n'+boot
compile(runner_source,'track.py','exec')
source=f'GROUP_ID={batch!r}\nGROUP_SHA={sha(auth)!r}\nRUNNER={runner_source!r}\n'+wrapper
compile(source,'group.py','exec')
dataset='mathewzhou/'+batch+'-grant'
slug='mathewzhou/ocamo-phase-iv-formal-module-i-group'
(root/'grant/ocamo-grants.json').write_bytes(auth)
(root/'grant/dataset-metadata.json').write_text(json.dumps({'id':dataset,'title':batch+' grant','licenses':[{'name':'other'}]}))
(root/'kernel/kernel-metadata.json').write_text(json.dumps({'id':slug,'title':'OCaMo Phase IV Formal Module I Group','code_file':'qualification.ipynb','language':'python','kernel_type':'notebook','is_private':True,'enable_gpu':False,'enable_tpu':False,'enable_internet':True,'dataset_sources':[dataset]}))
(root/'kernel/qualification.ipynb').write_text(json.dumps({'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3'}},'cells':[{'id':'formal-group','cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':source}]}))
(root/'public.json').write_text(json.dumps({'id':batch,'dataset':dataset,'notebook':slug,'tracks':public,'expiry':min(j['expiry'] for j in jobs),'freeze':freeze,'transport_sha256':sha(source.encode())}))
print(root)
