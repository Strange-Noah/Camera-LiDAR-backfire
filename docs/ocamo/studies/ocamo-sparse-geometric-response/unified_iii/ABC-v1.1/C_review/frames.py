"""Read only the accepted C and first clock block traces. No training or replay."""
from recover_C import *
import recover_C as rc
import numpy as np
from verify11 import verify
P=rc.P=Path(sys.argv[1])
snap=get(load(P/'snapshot.json'));reg=get(snap['registered'])
assert reg['config']==json.loads(json.dumps(CFG)) and snap['locked']
def summarize(k):
 ref=snap['accepted'][k];stage,part=k.split('/');timed=stage=='original'
 i=int(part.split('_')[0]);a=reg['inputs'][str(i+84*timed)][0].copy()
 a.update(stage=stage,index=part,i=i,e=0,repeat=0)
 x=json.loads(gzip.decompress(read(ref)))
 a.update(key=x['key'])
 assert verify(x,a)
 assert x['sequence']==hashid(a['track']['tokens']) and len(set(map(hashid,x['images'])))==40
 assert len(set(x['times']))==40
 sc=reg['scenes']['validation' if timed else 'inner'][str(i)]
 frames=[];events=[]
 for order,z in enumerate(x['events']):
  m,_,s=z['method'].partition('.');score=z['score'];tr=z['trace']
  key=dict(stage=stage,track=i,scene=sc,method=m,seed=s,e=z['e'],band=band(z['e']),repeat=z['repeat'],cpu=x['cpu'])
  events.append(key|dict(order=order,**score))
  t=0;last=score['initial'];integral=0;fresh=[]
  for j,q in enumerate(tr):
   assert abs(q['e_before']-last)<1e-7
   if q['delivery'] is not None:
    stamp=q['delivery']
    assert stamp>=t
    if stamp<score['H']:
     integral+=(stamp-t)*last;t=stamp;last=q['e_after'];fresh.append((stamp,last))
   keys='kind reason valid reliable condition calls queries done over cpu queue built map_s sample available delivery e_before e_after'.split()
   frames.append(key|dict(frame=j,**{('cpu_s' if f=='cpu' else f):q.get(f) for f in keys}))
  integral+=(score['H']-t)*last
  assert abs(integral/score['H']-score['A'])<1e-7 and abs(last-score['E'])<1e-7
  assert score['fresh']==len(fresh)
  if score['eligible']:
   lastbad=max((n for n,(_,e) in enumerate(fresh) if e>1+1e-8),default=-1)
   tail=fresh[lastbad+1:];dt=np.median(np.diff(x['times']))
   ok=len(tail)>=6 and score['H']-tail[0][0]>=5*dt
   assert score['stable']==ok and abs(score['cap']-(tail[0][0] if ok else score['H']))<1e-7
 return frames,events,dict(task=k,sha256=ref['sha256'],experiment=x['key'],cpu=x['cpu'],elapsed=x['elapsed'],rss_kib=x['rss_kib'])
with ThreadPoolExecutor(4) as pool:
 out=list(pool.map(summarize,sorted(k for k in snap['accepted'] if k.startswith(('original/','C/')))))
frames,events,units=zip(*out)
frames=sum(frames,[]);events=sum(events,[])
assert len(frames)==45600 and len(events)==1152
write('traces',frames);write('readback',units)
def table(rows,keys):
 out=[]
 for k,g in sorted(group(rows,keys).items()):
  d=dict(zip(keys,k));n=len(g)
  d.update(n=n,moves=sum(q['kind']=='MOVE' for q in g),keep=sum(q['kind']=='KEEP' for q in g),missing=sum(q['kind']=='NO_RESULT' for q in g))
  a=[q for q in g if q['reliable'] is not None]
  d.update(valid=avg(q['valid'] for q in g),assessed=len(a),few=sum(q['reliable']<6 for q in a),no_reliable=sum(q['reliable']==0 for q in a),ill=sum(q['condition']<1e-5 for q in a),max_reliable=max([q['reliable'] for q in a],default=None))
  if g[0]['stage']=='original':
   times=np.array([q['done']*1000 for q in g])
   d.update(p50=np.percentile(times,50),p95=np.percentile(times,95),maximum=max(times),over=sum(q['over'] for q in g),queue_ms=avg(q['queue']*1000 for q in g),cpu_ms=avg(q['cpu_s']*1000 for q in g),calls=avg(q['calls'] for q in g),queries=avg(q['queries'] for q in g),built_ms=avg(q['built']*1000 for q in g),map_ms=avg((q['map_s']-q['built'])*1000 for q in g if q['map_s'] is not None))
  out.append(d)
 return out
c=[q for q in frames if q['stage']=='C'];v=[q for q in frames if q['stage']=='original'];ev=[q for q in events if q['stage']=='original']
write('C_diagnosis',table(c,['band','seed']));write('C_counts',table(c,['band']))
write('timing',table(v,['cpu','method','seed','repeat']));write('timing_descriptive',table(v,['cpu','method']))
write('reasons',[dict(stage=k[0],method=k[1],kind=k[2],reason=k[3],n=len(g)) for k,g in group(frames,['stage','method','kind','reason']).items()])
write('validation_events',ev)
for q in ev:assert q['eligible']
write('validation_main',reduce_rows(reduce_rows(ev,['method','scene','track']),['method']))
write('validation_seeds',[dict(method=m,seed=s,stable=sum(q['stable'] for q in d),confirm=sum(q['confirm'] for q in d),held=sum(q['held'] for q in d),total=len(d)) for (m,s),d in sorted(group(ev,['method','seed']).items())])
pairs=[]
for key,g in group(ev,['scene','track','cpu']).items():
 idx={r['method']+('.'+r['seed'] if r['seed'] else ''):r for r in g}
 for m,q in idx.items():
  for ref in contrasts(m):
   p=idx[ref];assert abs(q['initial']-p['initial'])<1e-8
   pairs.append({k:q[k] for k in ['method','scene','track','seed']}|dict(reference=ref.split('.')[0],**{k:q[k]-p[k] if None not in (q[k],p[k]) else None for k in MET}))
write('validation_pairs',pairs)
write('validation_delta',reduce_rows(reduce_rows(pairs,['method','reference','track']),['method','reference']))
print('verified',len(c),len(v),len(ev),len(pairs))
