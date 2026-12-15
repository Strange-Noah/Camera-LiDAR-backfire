from store15 import *
import numpy as np, math, csv, collections
from statistics import mean,median
from scipy.spatial.transform import Rotation
def summary(t):
 assert len(t)==40
 first=None;streak=0;post=[];changed=0;fresh=0;last=np.zeros(3);late=[]
 for j,x in enumerate(t):
  if not x.get('fresh_output',x.get('fresh',x.get('status')!='EMPTY')):continue
  e=x.get('error',x.get('so3_degrees'));assert e is not None and math.isfinite(e)
  fresh+=1
  v=x.get('theta',x.get('candidate'))
  if v is not None:
   changed+=int(np.linalg.norm(np.array(v)-last)>1e-12);last=v
  if first!=None:
   post.append(e)
   if e>1:late.append(j)
  streak=streak+1 if e<=1 else 0
  if first==None and streak>=5:first=j
 return dict(R=int(first!=None),H=int(first!=None and not late),E=t[-1].get('error',t[-1].get('so3_degrees')),confirm_frame=None if first==None else first+1,seconds=None if first==None else t[first].get('output_time'),post=len(post),postmax=max(post,default=None),late=len(late),first_relapse=late[0]+1 if late else None,fresh=fresh,changes=changed)
def both(task):
 n,i,v=task
 doc=get(v);assert doc['track_ordinal']==i and doc['partition']=='validation' and not doc['historical_test_opened']
 f=doc['frames'];cases=f['cases'];rows=[];extras=[]
 def append(name,t,**kw):rows.append(dict(key=name,i=i,cpu=f['cpu_model'],**summary(t),**kw))
 if n in ('q','gate','ow','ou'):
  for c in cases:
   if n=='q' and not c['protocol'].startswith('Q3_'):continue
   if n=='ou' and (c['retention']!=.025 or c['selector']!='OU' or c['budget']==12):continue
   t=c['trace'];p=c.get('p',c.get('retention'));name=f"{n}/{c.get('model',c.get('selector'))}/{p}/{c['budget']}"
   metrics={}
   if n=='q':
    for k in ('coarse_calls','verification_calls','coarse_queries','verify_queries','exact_acceptance'):
     metrics[k]=sum(x.get(k,0) for x in t)
    metrics['no_candidate_check']=sum(x.get('verification_calls',0)<2 for x in t)
   if n=='gate':
    for x in t:extras.append(dict(i=i,name=name,**{k:v for k,v in x.items() if type(v) in (bool,int,float)}))
   append(name,t,**metrics)
 elif n=='mech':
  for c in cases:
   m=c['module'];p=c['ratio'];k=c['kind'];t=c['trace']
   x=dict(ms=1000*mean(a['elapsed'] for a in t),calls=mean(a['calls'] for a in t))
   if m=='U5':x.update(accepted=mean(a['accepted'] for a in t))
   if m=='U6':
    x.update(wrong_hold=sum(a['before']>1 and not a['fresh'] for a in t),need=sum(a['before']>1 for a in t),worse=sum(a['error']>a['before']+1e-9 for a in t),damaged=sum(a['before']<=1 and a['error']>1 for a in t),full=sum(a['full'] for a in t))
    for j in (14,20,28):
     if t[j]['shift']!=t[j-1]['shift']:
      y=[dict(fresh=False,error=0)]*j+t[j:]
      x['delay_'+str(j)]=((summary(y)['confirm_frame'] or 41)-j) if summary(y)['R'] else None
   append(f"{m}/{p}/{k}/{c.get('lam',c.get('steps',c.get('perturb')))}",t,**x)
 else:
  for p in [.025,.05]:
   a=sorted([x for x in cases if x['ratio']==p],key=lambda z:z['frame'])
   assert [x['frame'] for x in a]==list(range(40))
   for x in a:
    arms=x['arms'];K=math.ceil(x['n']*p)
    assert len({u['identity'] for k,u in arms.items() if k.startswith('T2_')})==1
    assert arms['T2_A0']['size']==K
    h={z:arms['PF'+z] for z in ('2A','3A','2B','3B')}
    miss='PF2C' not in arms and p==.05
    if miss:assert x['visible']<K
    u=dict(i=i,j=x['frame'],p=p,N=x['n'],V=x['visible'],K=K,miss=miss,vis=x['visible']/x['n'],recall=h['2A']['extra']['recall'],sameA=h['2A']['identity']==h['3A']['identity'],sameB=h['2B']['identity']==h['3B']['identity'],vis_keep=h['3A']['extra']['visible']/max(1,x['visible']),e=arms['T2_A0']['error'],sameC=arms['PF2C']['identity']==arms['PF3C']['identity'] if 'PF2C' in arms and 'PF3C' in arms else None)
    if 'local' in x:
     l=x['local'];r=l['reference'];c=l['cert']
     u.update(mm=l['error'],loss_diff=l['exact_difference'],pose_diff=l['pose_difference'],attempts=c['visible'],hits=c['certified'],checks=c['check_s'],refresh=c['refresh_s'],calls_saved=r['query']-c['query'],raw=r['elapsed'],cert=c['elapsed'],accepted=c['accepted'])
    extras.append(u)
   for k in sorted(set.union(*(set(x['arms']) for x in a))):
    t=[x['arms'].get(k,dict(status='EMPTY',error=None)) for x in a]
    if any(v['error'] is None for v in t):
     rows.append(dict(key=f'U/{p}/{k}',i=i,cpu=f['cpu_model'],missing=True));continue
    append(f'U/{p}/{k}',t,physical=mean(z['physical'] for z in t),calls=mean(z.get('calls',0) for z in t),ms=1000*mean(z.get('solver_s',0) for z in t),digest=sha(str([(z['identity'],z['physical']) for z in t]).encode()))
 return rows,extras
def batch(todo):
 def one(t):
  n,i,v=t;path=f'red/{n}-{i}.json'
  if Path(path).exists():return
  rows,ex=both(t);dump(path,dict(ref=v,rows=rows,ex=ex));print(n,i,len(rows),flush=True)
 list(ThreadPoolExecutor(5).map(one,todo))
if __name__=='__main__':
 Path('red').mkdir(exist_ok=True)
 todo=[]
 for n,f in [('q','Q3'),('ow','SGR_IV_MATCHED_OW_QUEUE_'),('gate','SGR_IV_LEGAL_GATE_QUEUE_'),('mech','MECHANISM'),('u','SELECTION'),('u','u-extend0-restored-state'),('u','u-extend1-restored-state')]:
  for i,v in load(f+'.json')['completed'].items():todo.append((n,int(i),v['artifact']))
 batch(todo)
