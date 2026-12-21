"""ABC-v1.1 host pacing. Run from the existing private root with abc11/src on PYTHONPATH."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'Acceleration'))
from elastic import window
from control11 import *
from control11 import np_norm
CONTROLLED_MAX=24
SUCCESS_INTERVAL=1800
def controlled_size(unclaimed,limit):
 # Keep phase order. Balance the second worker against its staggered start.
 return min(unclaimed,16 if limit>1 else CONTROLLED_MAX)
def next_launch(records,active,hist):
 # Only confirmed push results reset the interval. Ambiguous launches block every new claim.
 if any(not (D/k/'push').exists() for k in active):return SUCCESS_INTERVAL
 # Include every successful push, regardless of label ordering or late readback.
 paths=(D/k/'push' for k in {*hist,*active})
 last=max((load(f)['time'] for f in paths if f.exists()),default=0.)
 return max(0.,last+SUCCESS_INTERVAL-time.time())
def pause():
 rec,ac,h=states()
 left=next_launch(rec,ac,h)
 return min(120,max(5,left+1)) if left else 120
def advance():
 records,active,hist=states()
 changed=False
 issues=[]
 for label,d in active.items():
  try:changed=collect(label,d) or changed
  except (RuntimeError,subprocess.TimeoutExpired) as e:issues.append(e)
 if issues:
  if changed:report('PARTIAL READBACK')
  raise issues[0]
 if changed:report('READBACK')
 records,active,hist=states()
 delay=next_launch(records,active,hist)
 for k,g in graph().items():
  parts=[str(p) for p in g['parts'] if k+'/'+str(p) not in records]
  if not parts:
   mark=D/('stage_'+k)
   if not mark.exists():
    results={p:v['proof'] for p,v in records.items() if p.startswith(k+'/')}
    if k=='identity':
     assert len(results)==108
     inputs=load(D/'inputs')
     for p,u in results.items():
      a=inputs[p.split('/')[1]][0]
      assert u['sequence']==hashid(a['track']['tokens'])
     assert sum(np_norm(q['reference'])>math.pi/180+1e-10 for z,q in results.items() if int(z.split('/')[1])>=84)==20
    if k=='check':
     pilot=results['check/first']
     atomic(D/'capacity',persist(PREFIX+'CAPACITY',dict(probe=pilot,resources=CFG,admission='Free private CPU only, 4 h per worker, 22 GiB working-set ceiling, max four concurrent, no escalation',timing_frames=1056000)))
    if k=='identity':
     link={}
     for p,u in results.items():
      a=inputs[p.split('/')[1]][0]['track']
      key=hashid([a['scene'],a['camera'],u['images'],u['reference'],u['initial'][0]])
      link.setdefault(key,[]).append(p)
     atomic(D/'overlap',persist(PREFIX+'OVERLAP',dict(physical=link,scenes=18,observations=len({tuple(t) for z in results.values() for t in z['images']}))))
    atomic(mark,persist(PREFIX+'STAGE_'+k,dict(proof=results)))
    report('QUEUE_COMPLETE '+k)
   continue
  if active and (any(d['stage']!=k for d in active.values()) or k=='identity' and not any(v['stage']=='identity' for v in hist.values())):return True
  reserved=[i for d in active.values() for i in d['keymap']];assert len(reserved)==len(set(reserved))
  if k=='controlled':
   phase=lambda p:(int(p.split('_')[2]),int(p.split('_')[1]))
   first=min(map(phase,parts));parts=[p for p in parts if phase(p)==first]
  ready=[]
  for part in parts:
   if part in reserved:continue
   attempts=[v for v in hist.values() if v['stage']==k and part in v['failed']]
   if attempts:
    errors=[err[0] for v in attempts if v['end'] for name,err in v['end']['errors'].items() if name in (part,'bootstrap')]
    if len(attempts)>2 or any(z not in ('TimeoutError','ConnectionError','HTTPError','URLError') for z in errors):
     report('BLOCKED '+k+' '+part);return bool(active)
    if time.time()-max(v['at'] for v in attempts)<CFG['retry_wait_s'][len(attempts)-1]:continue
   ready.append(part)
  if not ready:return True
  pilot=records.get('check/first',{}).get('proof',{})
  times=[v['proof']['elapsed'] for z,v in records.items() if z.startswith(k+'/')]
  bounds=dict(check=1,identity=27,A=3,base=18,trainB=1,mine=24,adapt=1,B=2,negative=3,trainC=1,C=3,original=12,controlled=CONTROLLED_MAX,summary=1)
  capacity=bounds[k]
  if pilot:
   assert pilot['rss_kib']<22*1024**2 and pilot['generation']*20<11000
   if k=='base':capacity=min(capacity,max(1,int(11000/(pilot['generation']*32+90))))
  if times:capacity=min(capacity,max(1,int(11000/(max(times)*1.5+60))))
  limit=1 if k in ('check','summary') or k=='identity' and not hist else 4
  if k=='mine':limit=2
  limit=min(2,window(hist,limit))
  if delay>0 or len(active)>=limit:
   return True
  if k=='controlled':
   capacity=min(capacity,controlled_size(len(ready),limit))
   print('PACE',iso(),k,first,'waiting',len(ready),'batch',min(capacity,len(ready)),'cap',limit,flush=True)
  # Never replace other tasks while waiting to retry the throttled block.
  cooling=[v for v in hist.values() if v['stage']==k and isinstance(v.get('cause'),dict) and '429' in v['cause'].get('reason',[])]
  if cooling:
   last=max(cooling,key=lambda v:v['at'])
   n=max(sum(v['stage']==k and part in v['failed'] for v in hist.values()) for part in last['failed'])
   if time.time()-last['at']<CFG['retry_wait_s'][min(n,2)-1]:return True
  for _ in range(min(1,max(0,limit-len(active)))):
   if not ready:break
   subset=ready[:capacity];ready=ready[capacity:]
   label=k.lower()+'-'+str(len(list(D.glob('*/receipt')))).zfill(4)
   if (D/label).exists():raise RuntimeError('unconfirmed submission')
   send(k,[item(k,i,records) for i in subset],label);report('SUBMITTED '+label)
   break
  return True
 report('MACHINE_REVIEW_REQUIRED');return False

def run():
 with (D/'control.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert sha((S/'PROTOCOL.md').read_bytes())==PROTOCOL and CFG['test_locked']
  assert sha((S/'control11.py').read_bytes())=='e96a2bf2a4e47a97bbba9abebe49cf55fd2d1d00a30acc5137aa54ed2971b059'
  assert sha((S/'submit11.py').read_bytes())=='3a1200f896221dee5ffc9c5bb237e112702b1ebf0d3f3cfede44bd1f837c0fc1'
  assert load(D/'publication')['sha']=='872d19fc64ff5298ef3e4ddce13e03cadb598fec'
  print('PACED CPU',iso(),flush=True)
  failed=0
  while True:
   try:
    if not advance():break
    failed=0
   except Exception as err:
    failed+=1
    print(type(err).__name__,[(Path(f.filename).name,f.lineno) for f in traceback.extract_tb(err.__traceback__)[-6:]],flush=True)
    if failed>=3:report('BLOCKED CONTROL');break
    time.sleep(CFG['retry_wait_s'][failed-1]);continue
   time.sleep(pause())
if __name__=='__main__':run()
