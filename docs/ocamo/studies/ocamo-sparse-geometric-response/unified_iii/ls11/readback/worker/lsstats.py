"""Paired scene / trajectory summaries of the immutable archive. No fitting."""
import numpy as np
import json,gzip
from collections import defaultdict
from lsrun import unpack
def paired(A,B,sc,idx):
 names=['confirm','held','E','A','good']
 if all(A[i]['eligible'] for i in idx):names+=['stable','cap']
 dx=np.array([[float(A[i][k])-float(B[i][k]) for k in names] for i in idx])*[(-1 if k in ('confirm','held','A','cap') else 1) for k in names]
 g=np.array([sc[i] for i in idx]);labels=np.unique(g);r=np.random.default_rng(1213)
 out=dict(n=len(idx),columns=names,point=dx.mean(0),scenes={str(k):dx[g==k].mean(0) for k in labels},loto=[np.delete(dx,j,axis=0).mean(0) for j in range(len(g))],tracks=idx,worst=np.min(dx,axis=0),largest=np.max(dx,axis=0))
 if len(labels)>1:
  out['loso']=[dx[g!=s].mean(0) for s in labels]
  samples=r.choice(labels,(10000,len(labels)));v=np.zeros((10000,len(names)));n=np.zeros(10000)
  for k in labels:
   z=dx[g==k];i=np.nonzero(samples==k)[0]
   np.add.at(v,i,z[r.integers(len(z),size=(len(i),len(z)))].sum(1));np.add.at(n,i,len(z))
  out['q025_q95_q975']=np.quantile(v/n[:,None],[.025,.95,.975],axis=0)
 return out
def execute(a,paths):
 if a['stage']=='train-domain':return select_domain(a,paths)
 if a['stage']=='train-mapping':return mapping_selection(a,paths)
 events=defaultdict(list);metrics=defaultdict(lambda:defaultdict(list));scene=a['sc'];by=[];checks=[]
 for i in range(24):
  v=unpack(paths['a'+str(i)]);assert i==v['i']
  for row in v['rows']:
   c=row['cfg'];m=c['model'];es=row['events'];assert len(es)==40
   if c['p']!=1 or c.get('lag'):continue
   key=c['clock']+'/'+m
   metrics[key][i].append(row['score'])
   for e in es:
    for group in ['all','scene'+str(scene[i]),'track%03d'%i,e['phase'],e['band'],'scene%d/'%scene[i]+e['phase']+'/'+e['band']]:
     events[key,group].append(e)
   t=row['score'];cf=next((e['j'] for e in es if t['tc'] is not None and abs(t['tc']-e['time'])<1e-7),None)
   by.append(dict(track=i,method=key,repeat=c.get('repeat'),first_harm=row['first_harm'],confirm=cf,first_exit=next((e['j'] for e in es if cf is not None and e['j']>cf and e['exit']),None),trajectory=[[e['j'],e['time'],e['fresh'],e['e0'],e['e1'],*[e.get('all',{}).get(k) for k in ('G','D','P')]] for e in es]))
  audit=unpack(paths['v'+str(i)])
  for r in audit['rows']:
   for s in r['states']:checks.append(s)
 out=[]
 for (key,group),e in events.items():
  for subset in ['all','eligible','at_return']:
   d=[q[subset] for q in e if subset in q]
   out.append(dict(key=key,group=group,subset=subset,n=len(e),with_calls=sum(bool(q['observed']) for q in e),analyzed=len(d),no_start=sum(bool(q['observed']) and q.get('old_index') is None for q in e),harm=sum(q['harm'] for q in e),inside=sum(q['e0']<=1 for q in e),exit=sum(q['exit'] for q in e),residual=max((z['residual'] for z in d),default=None),opportunity=sum(z['opportunity'] for z in d),unused=sum(z['unused'] for z in d),mislead=sum(bool(z['loss_down_error_up']) for z in d),p_changed=sum(abs(z['P'])>1e-8 for z in d),ties=sum(z['tie_n']>1 for z in d),**{k:float(np.mean([z[k] for z in d])) if d else None for k in ['G','D','P']}))
 summary=[];compare={};detail={}
 for k,v in metrics.items():
  assert len(v)==24
  names=['confirm','held','E','stable','cap','active','preserved','A','good','fresh','rises','maximum','tc','last5','post_bad','entry','continuous','gap','evidence','tail5','tail11','half']
  detail[k]={i:dict(eligible=t[0]['eligible'],**{m:float(np.mean(a)) if (a:=[z[m] for z in t if z[m] is not None]) else None for m in names}) for i,t in v.items()}
 for k,w in detail.items():
  ref=detail.get(k.split('/')[0]+'/C0')
  for p in ['full','outside','inside']:
   idx=sorted(i for i in w if p=='full' or w[i]['eligible']==(p=='outside'))
   assert len(idx)==dict(full=24,outside=20,inside=4)[p]
   E=[w[i]['E'] for i in idx]
   summary.append(dict(key=k,population=p,n=len(idx),terminal=np.percentile(E,[50,90,100]),**{m:float(np.mean(a)) if (a:=[w[i][m] for i in idx if w[i][m] is not None]) else None for m in names}))
   if ref and not k.endswith('/C0'):compare[k+'/'+p]=paired(w,ref,scene,idx)
 return dict(rows=summary,paired=compare,tracks=detail,waterfall=by,failure=out,identity={key:sum(c.get(key,0) for c in checks) for key in ['n','distance1','distance10','neighbor_diff','x_diff','score_diff','weight_diff','winner_change','legacy_diff','first_old']},max_loss=max(c.get('loss_delta',0) for c in checks))

def mapping_selection(a,paths):
 """Train-internal only. Average directions, then radii within each stress stratum.
 Keep the original-population and controlled-start estimates explicit."""
 arm=defaultdict(list);record=[];seen=set()
 for ref in paths.values():
  x=unpack(ref);i=x['i'];s=x['s']
  assert 72<=i<84 and (i,s) not in seen
  seen.add((i,s));sc=0 if i<78 else 1
  assert len(x['rows'])==22
  for r in x['rows']:
   y=r['score'];model=r['model'];w=r['mapping']
   assert len(r['trace'])==40
   arm[model,w].append((sc,i,s,y))
   record.append(dict(i=i,s=s,model=model,w=w,score=y))
 assert seen=={(i,-1) for i in range(72,84)}|{(i,j) for i in [72,78] for j in range(37)}
 def aggregate(rows,field,filter_):
  by=defaultdict(list)
  for sc,i,s,y in rows:
   if filter_(s,y) and y[field] is not None:by[sc,i,-1 if s<0 else (0 if s==0 else 1+(s-1)//6)].append(y[field])
  tracks=defaultdict(list)
  for (sc,i,r),v in by.items():tracks[sc,i].append(np.mean(v))
  scenes=defaultdict(list)
  for (sc,i),v in tracks.items():scenes[sc].append(np.mean(v))
  return float(np.mean([np.mean(v) for v in scenes.values()])) if by else None
 def summary(rows):
  out={}
  for tag,filter_ in [('original',lambda s,y:s==-1),('zero',lambda s,y:s==0),('near',lambda s,y:1<=s<=18),('far',lambda s,y:s>=19),('stress',lambda s,y:s>=0)]:
   out[tag]={k:aggregate(rows,k,filter_) for k in ['stable','cap','preserved','active','fresh','A','E','good','changes']}
  return out
 detail={m+'/'+w:summary(v) for (m,w),v in arm.items()}
 assert len(detail)==22
 def vector(y):
  return np.array([y['far']['stable'],y['far']['cap'],1-y['zero']['preserved'],1-y['near']['preserved'],y['stress']['A'],y['stress']['E'],y['stress']['good'],y['zero']['active'],y['near']['active']])
 ref=vector(detail['C0/W1-raw'])
 pool=[];values={}
 for w in sorted(set(w for m,w in arm if w!='W0')):
  v=np.mean([vector(detail[m+'/'+w]) for m in ('C0','C2','C3')],axis=0);values[w]=v
  assert np.isfinite(v).all()
  if v[0]<ref[0] or v[2]>ref[2] or v[3]>ref[3] or v[7]+v[8]+v[2]+v[3]<2-1e-8:continue
  pool.append((-v[0],v[1],(v[2]+v[3])/2,v[4],v[5],w))
 return dict(rows=record,detail=detail,values=values,qualified=sorted(pool),selected=min(pool)[-1] if pool else 'W1-raw',fallback=not pool,holdout_only=True)

def select_domain(a,paths):
 from collections import Counter
 rows=[];bad=Counter();seen=set();names=['05','01','4V','Free']
 for f in paths.values():
  x=unpack(f);i=x['i'];assert i in range(0,72,6)
  for v in x['rows']:
   j=v['j'];k=v['k'];uid=(i,j,k);assert uid not in seen;seen.add(uid)
   if v.get('empty'):bad['empty']+=1;continue
   assert not v['nesting_errors']
   for task,g in v['results'].items():
    if g.get('na'):bad['no_bad_'+task]+=1;continue
    for key,z in g.items():
     if type(z)==dict and 'status' in z:bad[z['status']]+=1
   task='protect' if v['r']<=1 else 'recovery'
   ev=v['results'][task];b=dict(i=i,j=j,k=k,r=v['r'],group=task,na=bool(ev.get('na')))
   for d in names:
    z=ev.get(d,{});ok=z.get('status')=='verified'
    b[d]=bool(z['positive']) if ok else None
    b[d+'_gamma']=z.get('gamma');b[d+'_status']=z.get('status')
    if ok:
     b[d+'_base']=z['base']['regret'];b[d+'_extra']=z['extra']['regret']
   rows.append(b)
 assert seen=={(i,j,k) for i in range(0,72,6) for j in [0,10,20,30] for k in range(37)}
 by={};useful=True;incomplete=bool(bad['empty'])
 for task in ['protect','recovery']:
  diag=[r for r in rows if r['group']==task and not r['na']]
  pos=[r for r in diag if r['Free']]
  m=len({(r['i'],r['j']) for r in diag if r['Free'] is not None})
  if m<10 or not pos:useful=False
  by[task]=dict(n=len(diag),frames=m,den=len(pos),reference_missing=sum(r['Free'] is None for r in diag))
  for d in names:
   n=sum(r[d] is True for r in pos);u=sum(r[d] is None for r in pos);v=by[task]['reference_missing']
   by[task][d]=dict(hits=n,pair_missing=u,lower=n/max(1,len(pos)+v),upper=(n+u+v)/max(1,len(pos)+v))
 selected='Free'
 for d in names[:-1]:
  if all(t[d]['lower']>=.9 for t in by.values()):selected=d;break
  if all(t[d]['upper']>=.9 for t in by.values()):incomplete=True;break
 return dict(rows=rows,counts=dict(bad),summary=by,selected=None if incomplete else selected if useful else '05+Free',complete_population=len(seen),resolve_first=incomplete)
