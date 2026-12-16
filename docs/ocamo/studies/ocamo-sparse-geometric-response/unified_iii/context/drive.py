"""After UIII terminal readback, three disjoint worker slots. No resubmission on ambiguous state."""
from matrix import *
from collect_ctx import recover
import fcntl,datetime
def finished(label):return (base/label/'released').exists()
def complete(label):
 d=base/label
 return finished(label) and (d/'end').exists() and not load(d/'end')['errors'] and len(list(d.glob('*.verified')))==len(load(d/'receipt')['keymap'])
def stamp(status):
 jobs={}
 for p in sorted(base.glob('*/receipt')):
  folder=p.parent;receipt=load(p);label=folder.name
  accepted={x.stem:load(x) for x in folder.glob('*.verified')}
  end=load(folder/'end') if (folder/'end').exists() else None
  jobs[label]=dict(entry=receipt['entry'],accepted=accepted,pending=sorted(set(receipt['keymap'])-set(accepted)),end=end,release=load(folder/'released') if finished(label) else None,complete=complete(label))
 ref=persist('SGR_CONTEXT_CONTINUATION',dict(registration=registration(),reconcile=load(base/'fit.corrected'),tables=load(base/'tables.ref') if (base/'tables.ref').exists() else None,state=status,work=jobs,source=load(base/'source.ref'),original_uiii=load('joint/latest'),github=load('joint/github_ctx.json')['sha'] if Path('joint/github_ctx.json').exists() else None,locked=True))
 dump(base/'latest',ref);print(datetime.datetime.now().isoformat(),status,ref['sha256'])
def cycle():
 for x in base.glob('*/receipt'):
  if not finished(x.parent.name):recover(x.parent.name)
 active=[p.parent.name for p in base.glob('*/receipt') if not finished(p.parent.name)]
 if active:stamp('AWAITING_READBACK '+','.join(active))
 deps={'motion':[],'fit':['prep'],'natural':['fit','motion'],'fixed':['fit','motion'],'short':['fit','motion']}
 for label,need in deps.items():
  if (base/label).exists():
   if not (base/label/'receipt').exists():raise RuntimeError('partial generation, require identity review')
   continue
  if all(complete(t) for t in need):
   stage,items=schedule(label);send(stage,items,label);stamp('SUBMITTED '+label);active.append(label)
 if active:return True
 if not all(complete(t) for t in ['prep',*deps]):stamp('BLOCKED');return False
 subprocess.run([sys.executable,'ctx/tables.py'],check=True)
 stamp('MACHINE_READBACK_DONE');return False
if __name__=='__main__':
 if len(sys.argv)==1:
  with (base/'log').open('ab') as stream:
   print(subprocess.Popen([sys.executable,'-u','ctx/drive.py','run'],stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True).pid)
 else:
  lock=(base/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  failed=0
  for t in range(400):
   try:
    if not cycle():break
    failed=0
   except Exception as ex:
    import traceback
    print(type(ex).__name__,[(Path(f.filename).name,f.lineno) for f in traceback.extract_tb(ex.__traceback__)[-6:]])
    failed+=1
    if failed>=6:stamp('REVIEW_REQUIRED');break
   time.sleep(min(600,130*(1+failed)))
