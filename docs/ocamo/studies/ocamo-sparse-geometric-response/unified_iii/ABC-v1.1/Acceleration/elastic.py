"""CPU admission only. Keep the frozen task, collection and worker code unchanged."""
from control11 import *
import control11 as c
def window(history,limit):
 # Recover one slot only after a pair of clean admissions. Cap at three during GPU work.
 ceiling=4 if (D/'pilot_released').exists() else 3
 throttle=[v for v in history.values() if isinstance(v.get('cause'),dict) and '429' in v['cause'].get('reason',())]
 ceiling=min(limit,ceiling,CFG['provider_parallel_limit'])
 if not throttle:return ceiling
 latest=max(x['at'] for x in throttle)
 clean=sum(v['status']=='COMPLETE' and not v['failed'] and v['end']['started']>latest for v in history.values() if v['end'])
 # Prolonged throttling must not trigger a rapid new probe.
 if time.time()-latest<3600 or clean<2:return 1
 baseline=load(D/'elastic_start')
 paired=sum(v['status']=='COMPLETE' and not v['failed'] and v['end'] and v['end']['started']>max(latest,baseline) for v in history.values())
 return min(ceiling,2+int(paired>=1)+int(paired>=4))
def run():
 c.admission_limit=window
 lock=(D/'control.lock').open('a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 failed=0
 print('ELASTIC CPU',iso(),flush=True)
 while True:
  try:
   if not advance():break
   failed=0
  except Exception as err:
   failed+=1
   print(type(err).__name__,[(Path(f.filename).name,f.lineno) for f in traceback.extract_tb(err.__traceback__)[-6:]],flush=True)
   if failed>=3:report('BLOCKED CONTROL');break
   time.sleep([60,300][failed-1]);continue
  time.sleep(120)
if __name__=='__main__':run()
