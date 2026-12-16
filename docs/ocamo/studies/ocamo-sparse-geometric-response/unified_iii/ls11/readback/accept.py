"""Read-only acceptance on verified LS-v1.1 output archives. No model, network or dataset."""
import gzip,hashlib,json,math,statistics as st,csv,sys
from pathlib import Path
from collections import Counter,defaultdict
D=Path(sys.argv[1] if len(sys.argv)>1 else 'ls11')
OUT=Path(sys.argv[2] if len(sys.argv)>2 else 'ls11/end')
OUT.mkdir(exist_ok=True,parents=True)
load=lambda p:json.loads(p.read_bytes())
def archive(k):
 d=load(D/k/'receipt');s=load(D/k/'state')
 for label,v in s['objects'].items():
  b=(D/k/(label+'.gz')).read_bytes()
  assert hashlib.sha256(b).hexdigest()==v['sha256'] and len(b)==v['bytes']
  a=json.loads(gzip.decompress(b))
  assert a['code']==d['code'] and a['key']==d['keymap'][label] and a['batch']==d['id']
  yield a
def write(name,rows):
 with (OUT/(name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
  w.writeheader();w.writerows(rows)
def groups(rows,keys):
 out=defaultdict(list)
 for r in rows:out[tuple(r[k] for k in keys)].append(r)
 for key,subset in sorted(out.items()):yield dict(zip(keys,key)),subset
def avg(x):
 a=[v for v in x if v is not None];return st.mean(a) if a else None
def med(x):
 a=[v for v in x if v is not None];return st.median(a) if a else None
def rate(x):
 a=[v for v in x if v is not None];return sum(a) if a else None
def within(x,y):return abs(x-y)<1e-8
mm=next(archive('mapselect'));dom=next(archive('domains'))
assert dom['complete_population']==1776 and not dom['resolve_first']
assert mm['holdout_only'] and not mm['fallback']
drows=dom['rows'];assert len(drows)==1776 and {(r['i'],r['j'],r['k']) for r in drows}=={(i,j,k) for i in range(0,72,6) for j in (0,10,20,30) for k in range(37)}
ds=[]
for g,tt in groups(drows,['group']):
 for d in ('05','01','4V','Free'):
  p=[r for r in tt if r['Free']];n=sum(r[d] is True for r in p)
  valid=[r for r in tt if r[d] is not None]
  q=dom['summary'][g['group']];assert len(p)==q['den'] and n==q[d]['hits']
  ds.append(dict(**g,domain=d,n=len(tt),verified=len(valid),positive=sum(r[d] for r in valid),free_positive=len(p),hits=n,lower=q[d]['lower'],median_margin=med(r[d+'_gamma'] for r in valid),median_base_regret=med(r[d+'_base'] for r in valid),median_extra_regret=med(r[d+'_extra'] for r in valid),extra_gt_005=sum(r[d+'_extra']>.05 for r in valid),base_gt_005=sum(r[d+'_base']>.05 for r in valid)))
write('domain_checks',ds)
print('DOM',[v for v in ds if v['domain']=='05'])
index={(r['i'],r['s'],r['model'],r['w']):r['score'] for r in mm['rows']}
assert len(index)==1892
scores=[];pair=[];cache=set()
for k in ['holddemo','hold0','hold1']:
 for a in archive(k):
  i=a['i'];s=a['s'];assert (i,s) not in cache;cache.add((i,s))
  allrows={(r['model'],r['mapping']):r for r in a['rows']};assert len(allrows)==22
  for (m,w),row in allrows.items():
   metric=index[i,s,m,w];assert metric==row['score']
   tr=row['trace'];assert len(tr)==40
   for j,t in enumerate(tr):
    assert t['j']==j and t['calls']==len(t['trials'])<=12 and (j==0 or tr[j-1]['theta']==t['before'])
    assert (t['available_at'] is not None)==t['fresh']
    if t['fresh']:assert 0<=t['incumbent_at']<=t['solver_returned_at']<=t['committed_at']<=t['available_at']<=t['done_at']
   r=None if s<0 else [0,.25,.5,1,2,5,10][(s+5)//6]
   if r is not None:assert abs(metric['initial']-r)<1e-6
   near=s in range(19);bad=near and metric['eligible']
   # For a nominal 1 degree start the maximum may include the rounded-up initial angle.
   # Use the actual delivered outputs to check threshold crossing in that case.
   if bad:assert r==1 and metric['maximum']>1+1e-8
   preserved=(False if bad else metric['preserved']) if near else None
   scores.append(dict(track=i,state=s,model=m,w=w,radius=r,band='I' if s==-1 else 'zero' if s==0 else 'near' if s<=18 else 'far',initial=metric['initial'],boundary=int(bad),preserved=preserved,active=preserved and metric['fresh']>=5,stable=None if bad else metric['stable'],cap=None if bad else metric['cap'],A=metric['A'],E=metric['E'],good=metric['good'],confirm=metric['confirm'],held=metric['held'],changes=metric['changes'],fresh=metric['fresh'],entry=metric['entry'] if not bad else None,H=metric['H'],calls=sum(x['calls'] for x in tr),cpu=a['cpu'],worker=k))
   if w=='W1':
    old=allrows[m,'W1-raw']['trace'];diff=next((j for j in range(40) if old[j]['theta']!=tr[j]['theta']),None)
    request=next(((j,b) for j in range(40) for b,(x,y) in enumerate(zip(old[j]['trials'],tr[j]['trials'])) if x[0]!=y[0]),None)
    first=next((j for j in range(40) if old[j]['pose_sha']!=tr[j]['pose_sha']),None)
    pair.append(dict(i=i,s=s,m=m,first_pose=diff,first_request=request,sha_first=first,stable_raw=allrows[m,'W1-raw']['score']['stable'],stable_norm=metric['stable']))
assert len(scores)==1892 and len(cache)==86
write('holdout_rows',scores);write('scale_check',pair)
print('pairs',len(pair),sum(x['first_pose']!=None for x in pair),sum(x['first_request']!=None for x in pair))
print('boundary',sum(x['boundary'] for x in scores))
comp=[]
for g,t in groups(scores,['model','w']):
 for band in ['I','zero','near','far']:
  u=[v for v in t if v['band']==band]
  comp.append(dict(**g,band=band,n=len(u),stable=rate(x['stable'] for x in u),cap=avg(x['cap'] for x in u),active=rate(x['active'] for x in u),preserved=rate(x['preserved'] for x in u),mean_A=avg(x['A'] for x in u),mean_E=avg(x['E'] for x in u),confirm=sum(x['confirm'] for x in u),held=sum(x['held'] for x in u)))
write('holdout',comp)
print('W',[(r['model'],r['w'],r['band'],r['stable'],r['preserved'],r['cap']) for r in comp if r['w'] in ('W0','W1','W1-raw')])
print('zero',sum(bool(x['preserved']) for x in scores if x['band']=='zero'))
fits=[];seen=set();missing=[];controls=[]
for label in ['fitdemo','fitmore1']:
 for z in archive(label):
  for r in z['rows']:
   i=z['i'];radius=r['r'];assert (i,radius) not in seen;seen.add((i,radius))
   if not r['tests']:missing.append([i,radius,r['missing']]);continue
   assert r['domain']=='05' and r['Q']==next(b for b in drows if b['i']==i and b['j']==0 and b['k']==r['k'])['05_gamma']
   controls.append(r['inverse']['witness'])
   seenruns=set()
   for trial in r['tests']:
    key=tuple(trial[k] for k in ('level','kind','objective','start','lr','seed'))
    assert key not in seenruns;seenruns.add(key)
    assert trial['seed']==20261127
    t=trial['trace'][-1];assert t['step'] in [300,1000] and math.isfinite(t['margin']) and math.isfinite(t['grad']) and trial['best']>=t['margin']-1e-12
    fits.append(dict(track=i,r=radius,Q=r['Q'],level=trial['level'],w=trial['kind'],objective=trial['objective'],start=trial['start'],lr=trial['lr'],steps=t['step'],best=trial['best'],last=t['margin'],extra=t['independent_regret'],base=t['regret'],degen=t['degenerate'],escape=t['escape'],grad=t['grad'],zero=t['zero_fraction']))
assert seen=={(i,r) for i in range(0,72,6) for r in [0,.5,5]}
print('fits',len(fits),len(controls),sum(controls),'missing',missing)
write('fit_runs',fits)
summary=[]
for g,t in groups(fits,['r','level','w','objective']):
 u=[]
 for k,t0 in groups(t,['track']):
  assert len(t0)==1 if g['level']==3 else len(t0)>=3
  u.append(max(t0,key=lambda f:f['best']))
 valid=[v for v in u if v['Q']>1e-6]
 summary.append(dict(**g,n=len(u),n_pos=len(valid),hit=sum(x['best']>1e-6 for x in valid),fidelity=med(x['best']/x['Q'] for x in valid),at_end_hit=sum(x['last']>1e-6 for x in valid),end_fidelity=med(x['last']/x['Q'] for x in valid),end_extra_med=med(x['extra'] for x in u),end_extra_gt005=sum(x['extra']>.05 for x in u),end_base_med=med(x['base'] for x in u),end_escape=sum(x['escape'] for x in u),end_degen=sum(x['degen'] for x in u)))
write('fit_checks',summary)
print('DIRECT')
for x in summary:
 if x['w']=='W1' and x['objective'] in ('hinge','LS','LT'):print(x['r'],x['level'],x['objective'],x['n_pos'],x['hit'],round(x['fidelity'],4) if x['fidelity'] is not None else None,x['at_end_hit'],x['end_extra_gt005'],x['end_escape'],x['end_degen'])
print('P1',[(k,[r['stable'] for r in t if r['band']=='I'],sum(r['preserved'] for r in t if r['band']=='near'),sum(r['stable'] for r in t if r['band']=='far')) for k,t in groups(comp,['w'])])
print('verified',[(r['w'],r['stable'],r['active']) for r in comp if r['band']=='I' and r['model']=='C2'])
bound=[];ind={};coverage=Counter()
for k in ['p0demo','bankrest']:
 for block in archive(k):
  i=block['i']
  for z in block['rows']:
   assert len(z['maps'])==24
   key=(i,z['j'],z['k']);assert key not in ind
   ind[key]=z['E'][0]
   if z['r']!=1:continue
   e=z['E'][:z['split']]
   assert within(e[0],1)
   y=next(y for y in drows if (y['i'],y['j'],y['k'])==key)
   bound.append(dict(i=i,j=z['j'],k=z['k'],start=e[0],self_bad=e[0]>1,other_close=sum(abs(v-1)<1e-10 for v in e[1:]),b05=y['05'],gamma=y['05_gamma'],free=y['Free']))
assert len(ind)==1776
write('boundary',bound)
print('SELF',Counter((u['self_bad'],u['b05']) for u in bound),sum(v['other_close'] for v in bound))
exclude={(r['i'],r['j'],r['k']) for r in bound if r['self_bad']}
for g,t in groups(drows,['group']):
 a=[v for v in t if (v['i'],v['j'],v['k']) not in exclude]
 print(g,len(a),Counter((v['Free'],v['05']) for v in a))
print('uncontaminated',Counter((r['r'],r['05']) for r in drows if r['r']!=1))
print('shared',Counter(x['first_request'] for x in pair).most_common(4))
pvals=[]
for label in ['holddemo','hold0','hold1']:
 for a in archive(label):
  u={(z['model'],z['mapping']):z['trace'] for z in a['rows']}
  for m in ('C0','C2','C3'):
   l,r=u[m,'W1-raw'],u[m,'W1']
   assert l[0]['before']==r[0]['before'] and l[0]['support']==r[0]['support']
   err=0;shared=0;delta=None
   for x,y in zip(l[0]['trials'],r[0]['trials']):
    if x[0]!=y[0]:
     delta=max(abs(t-v) for t,v in zip(x[0],y[0]));break
    shared+=1;err=max(err,abs(x[1]/l[0]['mass']-y[1]/r[0]['mass']))
   pvals.append(dict(track=a['i'],state=a['s'],model=m,same_requests=shared,normalized_loss_gap=err,first_different_request_rad=delta,first_pose_rad=max(abs(t-v) for t,v in zip(l[0]['theta'],r[0]['theta'])),final_error_difference_deg=abs(next(z['score']['E'] for z in a['rows'] if z['model']==m and z['mapping']=='W1')-next(z['score']['E'] for z in a['rows'] if z['model']==m and z['mapping']=='W1-raw'))))
write('request_audit',pvals)
print('scale',max(t['normalized_loss_gap'] for t in pvals),med(t['first_different_request_rad'] for t in pvals),max(t['first_different_request_rad'] or 0 for t in pvals),sum(t['final_error_difference_deg']>.05 for t in pvals))
pooled=[]
for k,tt in groups(scores,['w']):
 f=[r for r in tt if r['band']=='far'];z=[r for r in tt if r['band']=='zero'];n=[r for r in tt if r['band']=='near']
 assert len(f)==len(n) and len(n)==18*len(z)
 pooled.append(dict(**k,far_n=len(f),far_stable=sum(r['stable'] for r in f),far_rate=avg(r['stable'] for r in f),far_cap=avg(r['cap'] for r in f),zero_n=len(z),zero_safe=sum(r['preserved'] for r in z),near_n=len(n),near_safe=sum(r['preserved'] for r in n),near_active=sum(r['active'] for r in n)))
write('maps',pooled)
assert max([t for t in pooled if t['w']!='W0'],key=lambda x:x['far_rate'])['w']==mm['selected']
print('map checks',[(v['w'],v['far_stable'],v['near_safe'],v['far_cap']) for v in pooled])
print('speed coverage',Counter(v['cpu'] for v in scores))
Q=next(archive('summary'));trace=[]
for p in Q['waterfall']:
 if p['method']=='calls/C0' and p['track'] in (12,14,17,19,20):
  trace.extend(dict(track=p['track'],frame=j,time=t,fresh=f,before=e0,after=e1,G=G,D=d,P=P) for j,t,f,e0,e1,G,d,P in p['trajectory'])
assert len(trace)==200
write('failure_examples',trace)
def quant(x,q):return sorted(x)[math.ceil(q*len(x))-1]
timings=[]
for label in ('holddemo','hold0','hold1'):
 times=defaultdict(list)
 for a in archive(label):
  for row in a['rows']:
   if row['mapping'] not in ['W0','W1','W1-raw']:continue
   times[a['cpu'],row['model'],row['mapping']].extend(t['done_at']*1000 for t in row['trace'])
 for (cpu,m,w),v in times.items():timings.append(dict(batch=label,cpu=cpu,model=m,mapping=w,n=len(v),p50=med(v),p95=quant(v,.95),p99=quant(v,.99),maximum=max(v)))
write('instrumentation_ms',timings)
print('W1 timing',[(q['batch'],q['model'],round(q['p50'],2),round(q['p95'],2)) for q in timings if q['mapping']=='W1'])
print('raw scale first request',Counter(v['same_requests'] for v in pvals))
