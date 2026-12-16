from lsclock import *
from spec import hashid
from metrics import evaluate
import csv,io,gzip,json,os,time,platform
def unpack(p):return json.loads(gzip.decompress(p.read_bytes()))
def archive(a,paths):
 assert tests()
 i=a['i'];y=unpack(paths['truth']);assert y['i']==i
 truth=y['truth'];h0=list(csv.DictReader(io.StringIO(gzip.decompress(paths['table'].read_bytes()).decode())))
 old={z['condition']:z for z in h0 if int(z['i'])==i}
 ret=[];counts=np.zeros(7,int)
 for kind in ('native','matched','fixed','short'):
  x=unpack(paths[kind]);assert x['i']==i and x['input']==a['tokens'];x['truth']=truth
  for case in x['cases']:
   cfg=case['a'];tr=case['trace'];key=hashid(cfg);ref=old.pop(key);base=evaluate(x,case)
   assert len(tr)==40 and all(r['j']==j and r['before']==(tr[j-1]['theta'] if j else [0]*3) and (r['fresh'] or r['before']==r['theta']) and r['calls']==len(r['trials']) for j,r in enumerate(tr))
   diff=max(abs(float(ref[k])-base[k]) for k in ('mean','over1','confirmation','confirm','held','final','coverage','rise_count','after','change','calls','over','late','cross','ms95','cpu_ms'))
   assert diff<=1e-8,diff
   leg=score(tr,truth,'legacy_internal');proxy=score(tr,truth,'return_proxy')
   assert max(abs(leg[k]-base[b]) for k,b in [('E','final'),('A','mean'),('confirm','confirm'),('held','held')])<=1e-8
   assert all(leg[k]==proxy[k] for k in ('confirm','held','E','changes','fresh'))
   if kind=='matched':
    for z in tr:counts+=[1,z['fresh'],z['motion']>0,z['over'],z['over'] and z['fresh'],z['over'] and not z['fresh'],z['fresh'] and not z['over']]
   g=[r for r in tr if r['built'] is not None]
   build=sum(r['built']-r['features'] for r in g)*1000;post=sum(r['returned']-r['built'] for r in g)*1000
   assert all(abs(r['tree_ready']-(r['returned']-r['built']))<1e-8 for r in g)
   ret.append(dict(legacy_key=key,identity=hashid([x['key'],key,x['cpu'],x['batch']]),pose_digest=hashid([r['theta'] for r in tr]),cfg=cfg,H0=leg,H1=proxy,max_diff=diff,built_n=len(g),build_ms=build/len(g) if g else None,ready_to_done_ms=post/len(g) if g else None,amortized_build=build/40,delay_sum=sum(r['returned']-r['publication'] for r in tr if r['fresh'])))
 assert not old and len(ret)==144
 return dict(rows=ret,counts=counts.tolist(),tests=True)
def execute(a,paths):
 t=time.perf_counter();os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 if a['stage']=='archive':res=archive(a,paths)
 else:
  import importlib
  res=importlib.import_module(a['module']).execute(a,paths)
 res.update(i=a['i'],key=a['key'],elapsed=time.perf_counter()-t,cpu=next(l.split(':')[-1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')),affinity=sorted(os.sched_getaffinity(0)),versions=[platform.python_version(),np.__version__])
 return res
