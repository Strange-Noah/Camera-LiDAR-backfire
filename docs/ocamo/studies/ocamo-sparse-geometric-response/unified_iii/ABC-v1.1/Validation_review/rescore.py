"""Read each archived block in memory. Independently check geometry, identity and timing."""
from audit import *
from verify11 import verify
import numpy as np,gzip,math
from scipy.spatial.transform import Rotation as R
snap=get(load(P/'snapshot.json'));reg=get(snap['registered']);blocks=load(P.parent/'abc_val_private')
def one(k):
 m=blocks[k];stage,part=k.split('/');i,e,r=map(int,part.split('_'));v=snap['accepted'][k]
 x=json.loads(gzip.decompress(read(v)))
 assert x['code']==reg['code_sha256'] and x['batch']==m['id']
 a,files=reg['inputs'][str(84+i)];a=dict(a,i=i,stage=stage,index=part,key=m['key'],repeat=r,e=e)
 assert verify(x,a)
 assert hashid([{k:z[k] for k in ('e','method','repeat','score')} for z in x['events']])==m['events']
 for j,pair in enumerate(x['images']):assert pair==[files[f'im{j}']['sha256'],files[f'pc{j}']['sha256']]
 seq=list(TIMED);np.random.default_rng(np.random.SeedSequence([310019,i,e,r])).shuffle(seq)
 assert seq==[q['method'] for q in x['events'] if q['method']!='Hold']
 gt=R.from_rotvec(x['reference']);init=R.identity() if e==0 else gt
 if e>1:init=gt*R.from_rotvec(np.eye(3)[(e-2)%6//2]*(-1 if e%2 else 1)*np.deg2rad(.5 if e<8 else 5.))
 ts=x['times'];step=np.median(np.diff(ts));H=ts[-1]+step;assert step>0 and np.all(np.diff(ts)>0)
 rows=[];frames=[]
 for n,z in enumerate(x['events']):
  s=z['score'];tr=z['trace'];method=z['method'];arm,_,seed=method.partition('.')
  mid=dict(task=k,track=i,scene=reg['scenes']['validation'][str(i)],event=e,repeat=r,arm=arm,seed=seed,worker=m['label'],cpu=x['cpu'])
  if tr:assert (init.inv()*R.from_rotvec(tr[0]['before'])).magnitude()<1e-9
  err=np.rad2deg((gt.inv()*R.from_rotvec([init.as_rotvec()]+[q['theta'] for q in tr])).magnitude())
  assert abs(err[0]-s['initial'])<1e-7
  t=[0];es=[err[0]];clock=0
  for j,q in enumerate(tr):
   assert abs(err[j+1]-q['e_after'])<1e-7 and abs(err[j]-q['e_before'])<1e-7
   start=max(clock,ts[j]);clock=start+q['done'];assert abs(clock-q['finish'])<1e-8 and q['over']==(q['done']>CFG['budget_s'])
   if q['available'] is not None:
    stamp=start+q['available'];assert abs(stamp-q['delivery'])<1e-8
    if stamp<H:t.append(stamp);es.append(err[j+1])
   fields='kind reason calls queries done over queue available built map_s valid reliable condition sample decode points features solver_end latency e_before e_after'.split()
   frames.append(mid|dict(j=j,cpu_s=q['cpu'],cross=clock>(ts[j+1] if j<39 else H),**{f:q.get(f) for f in fields}))
  assert abs(np.diff(t+[H])@es/H-s['A'])<1e-7 and abs(es[-1]-s['E'])<1e-7
  ok=np.asarray(es)<=1+1e-8
  assert len(es)-1==s['fresh'] and bool(not ok[0])==s['eligible']
  idx=next((b for b in range(5,len(es)) if all(ok[b-4:b+1])),None)
  assert (idx is not None)==s['confirm'] and (idx is not None and all(ok[idx:]))==s['held']
  if ok[0]:
   assert s['preserved']==all(ok)
   if tr:assert s['active']==(all(ok) and len(es)>=6)
  else:
   b=max(j for j in range(len(es)) if not ok[j])+1
   stable=b+5<len(es) and H-t[b]+1e-10>=5*step
   assert stable==s['stable'] and abs(s['cap']-(t[b] if stable else H))<1e-7
  rows.append(mid|dict(order=n,**s))
 return rows,frames,dict(task=k,worker=m['label'],key=m['key'],sha256=v['sha256'],elapsed=x['elapsed'],cpu=x['cpu'],affinity=x['affinity'],versions=' '.join(x['versions']),peak_kib=x['rss_kib'])
def run(keys):
 results=[];units=[]
 with gzip.open(P/'frame_metrics.csv.gz','wt') as f,ThreadPoolExecutor(4) as pool:
  for rows,frames,unit in pool.map(one,keys):
   if not results:
    w=csv.DictWriter(f,list(frames[0]),lineterminator='\n');w.writeheader()
   results.extend(rows);units.append(unit);w.writerows(frames)
 for records,fn in [(results,'event_metrics'),(units,'verified_blocks')]:
  with (P/(fn+'.csv')).open('w') as f:
   w=csv.DictWriter(f,list(dict.fromkeys(k for r in records for k in r)),lineterminator='\n');w.writeheader();w.writerows(records)
 print(len(units),len(results),len(units)*1000)
if __name__=='__main__':run(sorted(blocks))
