"""Independent evaluation using relative arrival timestamps. No policy import."""
import numpy as np
from scipy.spatial.transform import Rotation as R
import gzip,json,sys,csv,itertools
from pathlib import Path
from spec import *
def evaluate(x,c):
 a=c['a'];tr=c['trace'];n=len(tr);assert n==40
 t=np.array([r['arrival'] for r in tr]);step=np.diff(t);assert min(step)>0
 end=np.r_[t[1:],t[-1]+np.median(step)]
 truth=R.from_rotvec(np.deg2rad([[0,r['shift'],0] for r in tr]))*R.from_rotvec(x['truth'])
 def err(k):return np.rad2deg((truth.inv()*R.from_rotvec([r[k] for r in tr])).magnitude())
 e=err('theta');before=err('before');fresh=np.array([r['fresh'] for r in tr])
 dt=end-t;delay=np.array([r['publication'] if r['fresh'] else dt[j] for j,r in enumerate(tr)])
 wall=np.array([r['returned'] for r in tr]);actual=dt.sum();pub=np.minimum(delay,dt)
 def integral(a,b):return (pub@a+(dt-pub)@b)/actual
 def event(j,k):
  ok=0
  for l in range(j,k):
   if fresh[l]:
    ok=ok+1 if e[l]<=1 else 0
    if ok>=5:return l
  return None
 h=event(0,n);rising=[] if h is None else np.flatnonzero((np.arange(n)>h)&fresh&(e>1))
 def when(j):return end[-1] if j is None else t[j]+delay[j]
 def first(flag):return when(next(iter(np.flatnonzero(flag&fresh)),None))
 def total(f):return sum(f(r) for r in tr)/40
 d=dict(i=x['i'],scope='pilot' if x['i'] in reps else 'extension',condition=hashid(a),cpu=x['cpu'],**{k:v for k,v in a.items() if k not in ('start','stop','kernel')})
 d.update(confirm=int(h is not None),held=int(h is not None and not len(rising)),after=int(fresh[h+1:].sum()) if h is not None else 0,rise_count=len(rising),rise_time=when(rising[0])-when(h) if len(rising) else None,max_post=max(e[h:]) if h is not None else None,confirmation=when(h),final=e[-1],mean=integral(before,e),over1=integral(before>1,e>1),best_gain=before[0]-min(e),first_update=first(np.array([r['motion']>0 for r in tr])),improve05=np.mean((before-e)>.05),t3=first(e<=3),t2=first(e<=2),coverage=fresh.mean(),change=np.mean([r['motion']>0 for r in tr]),calls=total(lambda r:r['calls']),queries=total(lambda r:r.get('queries',0)),over=sum(r['over'] for r in tr),late=sum(r['fresh'] and r['budget'] is not None and r['publication']>r['budget'] for r in tr),cross=(wall>dt).sum(),cpu_ms=1000*total(lambda r:r['cpu_total']),ratio=np.mean(wall/dt),horizon=end[-1],tree_ms=1000*total(lambda r:r['tree_ready']),solver_ms=1000*total(lambda r:r.get('solver',0)),selection_ms=1000*total(lambda r:r.get('setup',0)))
 for p in (50,95,99,100):d['ms'+str(p)]=np.percentile(wall*1000,p)
 for j,k in {'repeat':[(14,28),(28,40)],'jump':[(20,40)],'weak':[(20,40)]}.get(a['stress'],[]):
  h=event(j,k);d['recovery'+str(j)]=None if h is None else when(h)-t[j]
 return d
def write(p,rows):
 if not rows:return
 with open(p,'w') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
def paired(u,v):
 a=np.asarray(u);b=np.asarray(v);assert a.shape==b.shape==(24,3)
 D=(b-a)*np.array([1,-1,1]);rng=np.random.default_rng(1213)
 j=rng.integers(0,4,(10000,4,1))*6+rng.integers(0,6,(10000,4,6))
 out=D[j].mean((1,2))
 d={}
 for k,name in enumerate(['R','E','H']):
  d[name]=D[:,k].mean();d[name+'95']=np.quantile(out[:,k],.95)
  for m in [1,6]:
   vals=[np.delete(D[:,k],np.arange(i,i+m)).mean() for i in range(0,24,m)]
   d[name+str(m)+'low']=min(vals);d[name+str(m)+'high']=max(vals)
  d[name+'wins']=int(sum(D[:,k]<0));d[name+'losses']=int(sum(D[:,k]>0))
 d['NI']=d['R95']<=.05 and d['E95']<=.1
 return d
def main(base):
 data=[];audit=[];ben=[];bank=[];seen=set()
 for p in sorted(base.glob('*/*.verified')):
  f=p.with_suffix('.gz');b=f.read_bytes();assert hashlib.sha256(b).hexdigest()==json.loads(p.read_text())['sha256']
  x=json.loads(gzip.decompress(b))
  if x.get('stage')=='inner':continue
  for c in x['cases']:
   d=evaluate(x,c);key=(d['i'],d['condition'])
   assert key not in seen,key
   seen.add(key);data.append(d)
  for a in x.get('audit',[]):
   for m,g in a['models'].items():audit.append(dict(i=x['i'],j=a['j'],nonzero=a['nonzero'],model=m,dx=max(a['legacy']),dx_cache=max(a['legacy_cache']) if 'legacy_cache' in a else None,**g))
  for s,items in [('paired',ben),('bank',bank)]:
   for v in x.get(s,[]):items.append(dict(i=x['i'],**v))
 for k,rows in [('results',data),('audit',audit),('benchmark',ben),('bank',bank)]:write(base/(k+'.csv'),rows)
 print(len(data),len(audit),len(ben),len(bank))
if __name__=='__main__':main(Path(sys.argv[1]))
