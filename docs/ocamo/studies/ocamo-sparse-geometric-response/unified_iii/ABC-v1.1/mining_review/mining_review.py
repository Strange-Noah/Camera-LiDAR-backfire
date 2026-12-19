"""Read only frozen Train-fit mining outputs. No model calls or new experiments."""
from runtime11 import *
import csv,io,base64,gzip,statistics
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.special import expit
from verify11 import exact
VREF=dict(key=root+'ABC-v1.1/CONTINUATION_52f3b33804a4.json',sha256='52f3b33804a4daca07bca44fae93fb49bc7efe61eab32cc9380cd10e5d672a1e')
def write(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
  w.writeheader();w.writerows(rows)
def decode(s):return np.load(io.BytesIO(base64.b64decode(s)),allow_pickle=False)
def inspect(payload):
 key,v,scene,uid=payload
 seed,i=map(int,key.split('/')[1].split('_'))
 x=json.loads(gzip.decompress(read(v['ref'])))
 assert x['key']==v['key'] and x['seed']==seed and x['track']==i and x['part']==key.split('/')[1]
 assert x['stage']=='mine' and x['sequence']==uid and len(x['events'])==1
 evt=x['events'][0]; score=evt['score'];trace=evt['trace']
 assert evt['method']=='B1.'+str(seed) and evt['e']==evt['repeat']==0
 assert len(trace)==40 and score==v['proof']['events'][0]['score']
 pool={row['frame']:row for row in x['pool']}
 assert len(pool)==len(x['pool'])
 valid=[j for j,q in enumerate(trace) if len(q.get('Q',[]))]
 truth=R.from_rotvec(x['reference'])
 rules=Counter();eligible=0;attainable=0;miss=0;useful=0;chosen=0;trainable=0
 for j,q in enumerate(trace):
  assert not j or trace[j-1]['theta']==q['before']
  assert q['arrival']==x['times'][j] and q['calls']<=12
  assert (q['kind']=='NO_RESULT')==(q['available'] is None)
  if j not in valid:
   assert j not in pool
   continue
  e=q['e_before'];z=q['e_after'];gain=e-z
  gains=e-np.degrees((R.from_rotvec(q['Q']).inv()*truth).magnitude())
  assert np.isfinite(gains).all()
  preds=np.asarray(q['pred']);idx=q['selected']
  ok=[a for a,v in enumerate(preds) if expit(v[0])>=.65 and v[1]>.01]
  lengths=(R.from_rotvec(q['before']).inv()*R.from_rotvec(q['Q'])).magnitude()
  assert idx==min(ok,key=lambda a:(-preds[a,1],lengths[a],a),default=None)
  chosen+=int(idx is not None)
  if idx is not None:
   assert abs(gains[idx]-gain)<1e-8
   useful+=int(gain>.01)
  eligible+=int(gains.max()>.1)
  flags=[z-e>.5 or e<=1+1e-8<z,gains.max()>.1 and gain<=.01,idx is not None and expit(preds[idx,0])>=.9 and gain<0,score['eligible'] and not score['stable'] and j in valid[-5:]]
  ids=[t+1 for t,f in enumerate(flags) if f]
  assert ids==(pool[j]['rules'] if j in pool else [])
  if ids:
   data=decode(pool[j]['X']);assert data.shape==(len(gains),45) and np.isfinite(data).all()
   assert np.allclose(data[:,:42],q['X']) and np.allclose(data[:,43],gains,atol=1e-8)
   trainable+=1;rules.update(ids)
 assert trainable==len(pool)
 return dict(seed=seed,scene=scene,track=i,frames=len(trace),candidates_present=len(valid),states=len(pool),r1=rules[1],r2=rules[2],r3=rules[3],r4=rules[4],multi=sum(len(p['rules'])>1 for p in pool.values()),opportunity=eligible,selected=chosen,improved=useful,**{k:score[k] for k in ('eligible','stable','active','cap','confirm','held','A','E','initial','harm','moves','keep','missing','fresh')},sha256=v['ref']['sha256'])
def summarize(rows):
 out=[]
 for seed in SEEDS:
  d=[q for q in rows if q['seed']==seed]
  assert len(d)==72
  sums={k:sum(q[k] for q in d if q[k]!=None) for k in ('frames','candidates_present','states','r1','r2','r3','r4','multi','opportunity','selected','improved','eligible','stable','active','confirm','held','harm','moves','keep','missing','fresh')}
  means={k:statistics.mean(q[k] for q in d if q[k]!=None) for k in ('cap','A','E','initial')}
  out.append(dict(seed=seed,**sums,**means))
 return out
def run(dest):
 ref=get(VREF);reg=get(ref['registered']);assert reg['config']['protocol']==PROTOCOL and ref['locked']
 batches=[u for k,u in ref['closed'].items() if k.startswith('mine-')]
 items={}
 with ThreadPoolExecutor(4) as pool:
  for d in pool.map(get,batches):
   if d['status']=='NO_RUN_EVIDENCE':
    assert not d['accepted'];continue
   assert d['status']=='COMPLETE' and not d['failed']
   for k,v in d['accepted'].items():
    assert k not in items and ref['accepted'][k]==v['ref']
    i=k.split('_')[-1];a=reg['inputs'][i][0]['track'];assert a['partition']=='train'
    items[k]=(k,v,reg['scenes']['fit'][i],hashid(a['tokens']))
 exact(items,[f'mine/{s}_{i}' for s in SEEDS for i in range(72)])
 with ThreadPoolExecutor(4) as pool:
  rows=list(pool.map(inspect,[items[x] for x in sorted(items)]))
 dest.mkdir(exist_ok=True)
 write(dest/'per_track.csv',rows);write(dest/'seeds.csv',summarize(rows))
 print('verified',len(rows),sum(q['frames'] for q in rows))
if __name__=='__main__':run(Path(sys.argv[1]))
