"""ABC v1.1. Read-only audit of controller receipts. No sensor data, URLs or task resubmission."""
from control11 import *
from collections import Counter
from pathlib import Path
import numpy as np,csv
P=Path(__file__).resolve().parent
def save(name,rows):
 with (P/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
  w.writeheader();w.writerows(rows)
def main():
 rec,ac,h=states()
 attempts=[]
 for k in sorted({*ac,*h},key=lambda k:int(k.split('-')[-1])):
  path=D/k; ok=(path/'push').exists()
  if not ok and not (path/'uncertain').exists():continue
  t=load(path/('push' if ok else 'uncertain'))['time']
  if not ok and '429' not in load(path/'uncertain')['reason']:continue
  success=[s[1] for s in attempts if s[2]]
  concurrent=sum(v['end']['started']<=t<v['end']['end'] for v in h.values() if v['end'])
  attempts.append((k,t,int(ok),round((t-max(success))/60,2) if success else -1,concurrent,*[sum(0<t-v<minutes*60 for v in success) for minutes in [30,60,180,360,720,1440]],sum(t-u[1]<3600 for u in attempts)))
 x=attempts
 ctl=[a for a in x if a[0].startswith('controlled')]
 ts=[(k,v) for k,v in sorted(h.items()) if k.startswith('controlled') and v['status']=='COMPLETE']
 
 ctl=[q for q in ctl if int(q[0][-4:])<=202]
 ts=[(k,v) for k,v in ts if int(k[-4:])<=201]
 assert len(ctl)==131 and len(ts)==82
 names='batch epoch admitted gap_min other_live_prior_workers accepted30 accepted60 accepted180 accepted360 accepted720 accepted1440 attempts60'.split()
 save('admissions.csv',[dict(zip(names,row)) for row in ctl])
 recent=ctl[-100:]
 print('throttled',Counter(a[4] for a in ctl if not a[2]))
 for a,b in [(0,25),(25,28),(28,10000)]:
  print(a,b,Counter(q[2] for q in recent if a<=q[3]<b))
 hosts=sorted({z['proof']['cpu'] for k,t in ts for z in t['accepted'].values()})
 print('hardware',hosts)
 samples=[]
 for k,t in ts:
  e=t['end'];cpu,={z['proof']['cpu'] for z in t['accepted'].values()}
  push=load(D/k/'push')['time']
  samples.append(dict(batch=k,cpu=cpu,startup=e['started']-push,slot=(e['end']-e['started'])/6,finalize=t['at']-e['end'],rss=max(x['proof']['rss_kib'] for x in t['accepted'].values())/1024**2))
 save('worker_times.csv',samples)
 print('observed P50/P95/max block',np.percentile([x['proof']['elapsed'] for k,t in ts for x in t['accepted'].values()],[50,95,100]))
 print('peak GiB',max(v['rss'] for v in samples))
 for n in [8,24,52]:
  duration=(ts[-1][1]['at']-ts[-n-1][1]['at'])/n
  print('baseline',n,round(duration,2),round(74*duration/3600,2))
 print('prior release gap',[(k,round(v['at']-v['end']['end'])) for k,v in ts[-3:]])
 # Estimate only future CPU queue time. Each phase is a hard barrier.
 # Clock variation stays paired within a batch. Replace host-side disruptions with explicit sensitivity.
 summaries=[]
 for host in hosts:
  rows=[s for s in samples if s['cpu']==host];print(host,len(rows))
  if len(rows)<5:continue
  s=np.array([[r['startup'],r['slot'],min(150,r['finalize'])] for r in rows])
  print('host pattern',np.percentile(s,[50,95],axis=0))
  for parts in [[24],[12,12],[15,9],[16,8],[17,7],[18,6],[8,8,8],[6,6,6,6]]:
   rng=np.random.default_rng(310019)
   n=5000;clk=np.zeros(n);free=np.zeros(n);busy=np.zeros(n)
   for phase in range(18):
    barrier=clk.copy()
    for size in parts:
     start=np.maximum(barrier,free)+22
     a,b,d=s[rng.integers(len(s),size=n)].T
     worker=a+b*size
     busy+=b*size
     free=start+1800
     clk=np.maximum(clk,start+worker+d)
   q=np.percentile(clk/3600,[5,50,95])
   summaries.append(dict(cpu=host,split='+'.join(map(str,parts)),submissions=18*len(parts),p05_h=q[0],p50_h=q[1],p95_h=q[2],worker_h=np.median(busy)/3600))
   print(parts,np.round(q,2))
 save('scenarios.csv',summaries)
if __name__=='__main__':main()

