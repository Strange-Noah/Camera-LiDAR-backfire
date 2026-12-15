import numpy as np,hashlib,time
from METRICS import order
def prepare(ids,seed=0):
 tags=[hashlib.sha256(f'{seed}:{i}'.encode()).hexdigest() for i in ids]
 if len(set(tags))!=len(ids):raise ValueError
 perm=np.argsort(tags)
 rank=np.empty_like(perm);rank[perm]=np.arange(len(ids))
 return perm,rank
def pick(s,k,pair,mode):
 if not np.isfinite(s).all() or len(s)!=len(pair[0]):raise ValueError
 perm,rank=pair
 if not k:return np.array([],int)
 if mode==1:return perm[np.argsort(-s[perm],kind='stable')[:k]]
 if mode==2:return np.lexsort((rank,-s))[:k]
 tau=s[np.argpartition(-s,k-1)[k-1]]
 a=np.flatnonzero(s>tau);eq=np.flatnonzero(s==tau)
 j=np.r_[a,eq[np.argsort(rank[eq])[:k-len(a)]]]
 return j[np.lexsort((rank[j],-s[j]))]
def checks():
 n=0
 for size in [0,1,2,7,4096]:
  ids=np.arange(size)
  for seed in (0,1213,20261130,20261132):
   k=int(np.ceil(.025*size))
   for s in (np.ones(size),ids%3+0.,np.round(np.sin(ids),1),np.minimum(ids, max(0,size-k-3)).astype(float)):
    pair=prepare(ids,seed);ref=order(ids,s,seed)[:k]
    for m in [1,2,3]:
     assert np.array_equal(pick(s,k,pair,m),ref);n+=1
 for ids,s in [([1,1],[0.,1.]),([1,2],[1.,np.nan]),([1,2],[1.,np.inf]),([1,2],[1.,-np.inf])]:
  for m in range(4):
   try:
    if m:pick(np.array(s),1,prepare(ids),m)
    else:order(ids,np.array(s))
   except ValueError:n+=1;continue
   raise AssertionError
 return n
def bench(ids,s,mask,k):
 t=time.perf_counter_ns
 out=[]
 for _ in range(6):
  a={};last=t()
  def split(name):
   nonlocal last
   now=t();a[name]=(now-last)*1e-6;last=now
  raw=[f'0:{x}'.encode() for x in ids];split('identity')
  tie=[hashlib.sha256(x).hexdigest() for x in raw];split('sha')
  assert len(set(tie))==len(ids);split('unique')
  key=np.asarray(tie);neg=-s;split('keys')
  y=np.lexsort((key,neg));split('lex');o=y[:k].copy();split('cut_copy');z=np.sort(o);split('index_sort')
  np.argsort(neg,kind='stable');split('score_only')
  o=order(ids,s)[:k];np.sort(o);split('S0')
  pair=prepare(ids);split('cache')
  for m in (1,2,3):
   j=pick(s,k,pair,m);split('sort'+str(m));assert np.array_equal(j,o);last=t()
   np.sort(pick(s,k,pair,m));split('S'+str(m))
  sel=np.flatnonzero(mask);np.sort(sel[order(ids[sel],s[sel])[:k]]);split('S4')
  tau=s[o[-1]];e=np.flatnonzero(s==tau);np.argsort(pair[1][e]);split('boundary')
  out.append(a)
 return {k:float(np.median([v[k] for v in out[1:]])) for k in out[0]}
