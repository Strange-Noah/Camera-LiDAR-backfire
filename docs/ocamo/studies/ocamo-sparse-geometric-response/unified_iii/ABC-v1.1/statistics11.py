"""No selection. Preserve each paired clock cell and both axes of replication."""
from plan11 import *
from collections import defaultdict
import numpy as np,gzip,statistics
from verify11 import exact

def group(rows,fields):
 d=defaultdict(list)
 for r in rows:d[tuple(r[k] for k in fields)].append(r)
 return d
def avg(x):
 a=[q for q in x if q is not None]
 return float(np.mean(a)) if a else None
def compare(x):
 a=[q for q in x if q is not None]
 return dict(n=len(a),average=avg(a),sd=statistics.stdev(a) if len(a)>1 else None,low=min(a,default=None),high=max(a,default=None),positive=sum(q>0 for q in a),zero=a.count(0),negative=sum(q<0 for q in a),mixed=any(q>0 for q in a) and any(q<0 for q in a))
def read(p):
 with gzip.open(p) as f:return json.load(f)
def contrasts(m):
 if m in A and not m.endswith('A0'):return [m[:2]+'-A0']
 if m.startswith('B1.'):return ['C2-A0','C2-A1']
 if m.startswith('B2.'):return ['B1.'+m.split('.')[1],'C2-A1']
 if m.startswith('C-N.'):return ['C2-A0','C2-A1','B2.'+m.split('.')[1]]
 if m=='C2-Open':return ['C2-A0']
 return []
def aggregate(a,paths):
 scores=[];times=defaultdict(list);diag=[];training=[]
 for k,p in paths.items():
  if k.startswith('train') or k.startswith('adapt'):
   d=read(p)['result'];training.append(dict(task=k,history=d['history'],counts=d['counts'],hard=d['hard_size']));continue
  x=read(p)
  if x['stage']=='negative':
   for typ in ['original','actions','shift']:
    for (m,),d in group(x['rows'],['method']).items():
     z=[v[typ] for v in d if typ in v]
     diag.append(dict(method=m,track=x['track'],arm=typ,count=len(z),planned=len(d),accuracy=avg([r['accuracy'] for r in z]),action=avg([r['action_ok'] for r in z]),gain=avg([r['gain'] for r in z])))
   continue
  phase='inner' if x['stage'] in ('A','B','C') else 'validation';i=x['track']
  for evt in x['events']:
   m=evt['method'];e=evt['e'];rep=evt['repeat'];arm,_,seed=m.partition('.')
   band='original' if not e else 'zero' if e==1 else 'half' if e<8 else 'five'
   row=dict(split=phase,track=i,scene=a['scenes'][phase][str(i)],e=e,repeat=rep,method=m,arm=arm,seed=seed,cpu=x['cpu'],worker=x['batch'],band=band,**evt['score'])
   scores.append(row)
   if phase=='validation' and m!='Hold':
    times[m,band,rep,x['cpu']].extend((s['done']*1000,s['over'],s['queue'],s['calls'],s['queries'],s['available'] is not None) for s in evt['trace'])
 exact(((x['split'],x['track'],x['e'],x['repeat'],x['method']) for x in scores),expected())
 timing=[]
 for (m,b,r,cpu),z in times.items():
  t,v,q,l,n,f=zip(*z)
  timing.append(dict(m=m,band=b,rep=r,cpu=cpu,n=len(t),p50=np.percentile(t,50),p95=np.percentile(t,95),maximum=max(t),over=sum(v),rate=avg(v),wait_s=avg(q),calls=avg(l),queries=avg(n),coverage=avg(f)))
 metrics=['stable','cap','active','preserved','confirm','held','A','E','risk','move_rate','fresh_rate','good']
 raw=[];flips=[]
 for key,d in group(scores,['split','band','method','repeat']).items():
  raw.append(dict(key=key,n=len(d),counts={k:[sum(bool(x[k]) for x in d),sum(x[k]!=None for x in d)] for k in ['stable','active','confirm','held']},means={k:avg([x[k] for x in d]) for k in metrics}))
 for key,d in group(scores,['split','band','method','track','e']).items():
  if len(d)<2:continue
  field='stable' if d[0]['eligible'] else 'active'
  flips.append(dict(key=key,metric=field,flip=len(set(x[field] for x in d))>1))
 pairs=[]
 for key,d in group(scores,['split','track','e','repeat']).items():
  by={x['method']:x for x in d}
  for m,x in by.items():
   for ref in contrasts(m):
    y=by[ref];assert key[0]!='validation' or x['worker']==y['worker']
    pairs.append({k:x[k] for k in ['split','track','scene','band','e','repeat','arm','seed']}|dict(parent=ref.partition('.')[0],**{k:x[k]-y[k] if None not in (x[k],y[k]) else None for k in metrics}))
 def reduce(rows,fields):
  return [dict(zip(fields,key))|{k:avg([x[k] for x in d]) for k in metrics} for key,d in group(rows,fields).items()]
 def summarize(rows,extra):
  fields=['split','arm','band']+extra
  byseed=reduce(rows,fields+['track','scene','e','seed'])
  bytrack=reduce(reduce(byseed,fields+['track','scene','e']),fields+['track','scene'])
  byscene=reduce(bytrack,fields+['scene'])
  pers=reduce(reduce(byseed,fields+['track','scene','seed']),fields+['seed'])
  overall=[]
  for key,d in group(byscene,fields).items():
   overall.append(dict(zip(fields,key))|dict(scene={k:compare([x[k] for x in d]) for k in metrics},leave_one={k:compare([avg([x[k] for x in d if x['scene']!=s]) for s in sorted(set(x['scene'] for x in d))]) for k in metrics}))
  seeds=[dict(zip(fields,key))|{k:compare([x[k] for x in d]) for k in metrics} for key,d in group(pers,fields).items()]
  return dict(seed_summary=seeds,by_seed=pers,by_scene=byscene,by_track=bytrack,trajectory_mean=reduce(bytrack,fields),scene_summary=overall)
 return dict(matched=len(scores),event_metrics=scores,raw_counts=raw,timing=timing,clock_variability=flips,training=training,negative=diag,paired_deltas=pairs,table=summarize(scores,[]),contrasts=summarize(pairs,['parent']))

