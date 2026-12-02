"""Finish one A lease and archive its completed numeric checkpoints."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import runpy
import shlex
import subprocess
import sys
import time

stage = Path.cwd()
top = stage.parent
ops = runpy.run_path('lease.py')
lease = ops['read']('lease.json')
deployment = ops['read']('delivery.json')
assert lease['name'].startswith('ocamo-phase-iii-a-ii-')
ssh = ops['read']('ssh.json')
assert deployment['root']==lease['root']
pod = deployment['id']
folder = Path('docs/ocamo/studies/ocamo-phase-iii-geometric-selection/results/real-execution')
branch = 'repos/Strange-Noah/Camera-LiDAR-backfire/git/ref/heads/noah/ocamo-experiments'
get = ops['get_remote']
control = ops['api']('GET','pods/'+pod)
assert control['name']==lease['name'] and control['status']=='RUNNING'
assert ops['read']('remote-guard.json')['stop_at'] < lease['end']
key = 'ocamo-phase-iii-a-ii-1796187406'
assert lease['name']==key
ops['save']('collector-ready.json',dict(pod=pod,at=time.time(),expected_end=lease['end']))
published = set()
report = {
 'descriptors': ('AII_DESCRIPTORS.json', 'verified-real-descriptor-diagnostic.json'),
 'fitting': ('stage-s/S_DONE.json', 'real-fitting-complete.json'),
 'tradeoff': ('AI_TRADEOFF_DONE.json', 'validation-tradeoff-complete.json'),
 'banks': ('BANK_AUGMENTATION_COVERAGE.json', 'bank-augmentation-complete.json'),
}
export = r"""
import gzip,hashlib,json,sys
from pathlib import Path
r=Path(sys.argv[1]);k=sys.argv[2]
if k=='tradeoff': paths=sorted(r.glob('validation-tradeoff/*/*/result.json'))
elif k=='banks': paths=sorted(r.glob('bank-augmentation/*/*.json'))
elif k=='fitting': paths=sorted(r.glob('stage-s/*/result.json'))
else: raise ValueError(k)
counts=dict(tradeoff=960,banks=36,fitting=30)
assert len(paths)==counts[k]
with gzip.GzipFile(fileobj=sys.stdout.buffer,mode='wb',mtime=0,compresslevel=3) as f:
 def write(x):f.write(json.dumps(x,separators=(',',':'),allow_nan=False).encode()+b'\n')
 write({'stage':k,'count':len(paths),'format':'relative persistent receipt, SHA-256 and numeric output'})
 for p in paths:
  raw=p.read_bytes()
  j=json.loads(raw)
  record=dict(receipt=p.relative_to(r).as_posix(),sha256=hashlib.sha256(raw).hexdigest(),data=j)
  if k=='fitting':
   c=p.with_name('checkpoint.pt')
   with c.open('rb') as stream:hex=hashlib.file_digest(stream,'sha256').hexdigest()
   record['model']={'relative_asset':c.relative_to(r).as_posix(),'sha256':hex,'bytes':c.stat().st_size}
  write(record)
"""
while time.time()<lease['end']-45:
    try:
        current=ops['api']('GET','pods/'+pod)
        if current['status']=='EXITED':
            ops['save']('stopped.json', dict(id=pod,status='EXITED',when=time.time()))
            break
        pending=[]
        for key,(marker, filename) in report.items():
            if key in published:
                continue
            raw=get(ssh,lease['root'],marker,timeout=10)
            if not raw:
                continue
            receipt=json.loads(raw)
            if key=='banks' and receipt!={'effective':{'banks':60,'tracks':12},'d2-d3':{'banks':120,'tracks':24}}:
                continue
            if key=='descriptors' and (receipt['status']!='ACCEPTED' or receipt['tracks']!={'train':84,'validation':24}):
                continue
            if key=='fitting' and receipt['conditions']!=30:
                continue
            if key=='tradeoff' and receipt!={'frames':960,'landscapes':120,'tracks':24}:
                continue
            path=folder/filename
            (top/path).write_bytes(raw)
            selected=[str(path)]
            if key!='descriptors':
                target=folder/(key+'-continuation.jsonl.gz')
                tmp=(top/target).with_suffix('.partial')
                with tmp.open('wb') as data:
                    p=subprocess.run([*ssh,'ionice -c3 nice -n 10 python3 -B - '+shlex.join([lease['root'],key])],
                        input=export.encode(),stdout=data,stderr=subprocess.PIPE,timeout=120,check=True)
                tmp.replace(top/target)
                selected.append(str(target))
            pending.append((key,selected))
        if pending:
            parent=subprocess.check_output(['gh','api',branch,'--jq','.object.sha'],text=True,timeout=20).strip()
            names=[f for _,items in pending for f in items]
            receipt=subprocess.check_output([sys.executable,str(top/'publish_large.py'),str(top),parent,
                'Archive completed Phase III real-data continuation receipts',*names],timeout=240)
            ops['save'](f'archive-{int(time.time())}.json',json.loads(receipt))
            published.update(k for k,_ in pending)
        if set(report)==published:
            ops['save']('all-queues-archived.json',{'id':pod,'at':time.time()})
            for _ in range(12):
                if ops['stop_owned'](lease):
                    ops['save']('run-done.json',{'status':'EXITED'})
                    break
                time.sleep(4)
            break
    except (OSError,ValueError,subprocess.SubprocessError) as error:
        print(time.time(),type(error).__name__,flush=True)
    time.sleep(45)
