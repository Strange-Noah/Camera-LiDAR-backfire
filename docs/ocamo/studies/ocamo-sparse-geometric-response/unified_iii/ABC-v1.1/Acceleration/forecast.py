"""Production scheduling forecast. Per-host results do not pool CPU models."""
from control11 import *
from collections import defaultdict
import numpy as np
import csv
from elastic import window
P=Path(__file__).resolve().parent
def write(n,z):
 with (P/(n+'.csv')).open('w') as stream:
  w=csv.DictWriter(stream,list(z[0]),lineterminator='\n');w.writeheader();w.writerows(z)
def forecast():
 rec,ac,h=states();series=[];groups=defaultdict(list);probes=[]
 for label,v in sorted(h.items()):
  if not label.startswith('controlled') or len(v['accepted'])!=6:continue
  e=v['end'];host,={x['proof']['cpu'] for x in v['accepted'].values()}
  work=np.array([x['proof']['elapsed'] for x in v['accepted'].values()])
  t=load(D/label/'push')['time']
  row=dict(batch=label,cpu=host,push=t,start=e['started'],finish=e['end'],accepted=v['at'],work_s=work.sum(),worker_s=e['end']-e['started'],readback_lag=v['at']-e['end'],slot_s=v['at']-t)
  series.append(row);groups[host].extend(work);probes.append(v['at'])
 write('cpu_history',series)
 for k,w in groups.items():print(k,len(w),np.mean(w),np.percentile(w,[50,95]))
 # Only one batch after the initial switch so far. Use measured serial handoff cost.
 row=[q for q in series if '2.20GHz' in q['cpu']]
 t=np.array([x['slot_s'] for x in row])
 launch=float(np.median([a['push']-b['accepted'] for a,b in zip(series[1:],series) if a['push']>=b['accepted']]))
 print('serial cycle',np.mean(np.diff(probes[-11:])), 'launch',launch,'slots',np.mean(t),np.percentile(t,[50,95]))
 # Unfinished active phase is forecast separately. All future phases need four 6-track jobs each.
 todo=[str(z) for z in graph()['controlled']['parts'] if 'controlled/'+str(z) not in rec]
 phases=sorted({(int(k),int(e)) for i,e,k in [p.split('_') for p in todo]})
 print(iso(),len(todo),len(phases),window(h,4),list(ac))
 rng=np.random.default_rng(310019)
 results=[]
 for mode in ['serial','two','three','four','ramp']:
  total=np.zeros(10000)
  for phase in range(len(phases)-1):
   n={'serial':1,'two':2,'three':3,'four':4,'ramp':3 if not phase else 4}[mode]
   slots=np.zeros((len(total),n));host=np.zeros(len(total))
   for batch in range(4):
    pick=slots.argmin(1);i=np.arange(len(total))
    host=np.maximum(host,slots[i,pick])+launch
    slots[i,pick]=host+rng.choice(t,size=len(total))
   total+=slots.max(1)
  q=np.percentile(total/3600,[5,50,95])
  results.append(dict(mode=mode,full_phases=len(phases)-1,p05_h=q[0],p50_h=q[1],p95_h=q[2]))
  print(mode,q)
 write('forecast',results)
 print('full phases worker h',(len(phases)-1)*4*np.mean([a['worker_s'] for a in row])/3600)
if __name__=='__main__':forecast()
