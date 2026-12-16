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
