"""LS-A audit on original trajectories only. G,D,P concern BOBYQA requests only."""
from lsrun import *
from lsclock import *
def segment(e):
 return 'zero' if e<1e-10 else '0-.25' if e<=.25 else '.25-1' if e<=1 else '1-3' if e<=3 else '3-6' if e<=6 else '6+'
def execute(a,paths):
 truth=unpack(paths['truth'])['truth'];assert len(truth)==40
 out=[];i=a['i']
 for src in ['matched','fixed','uniform','native']:
  x=unpack(paths[src]);assert x['i']==i
  for c in x['cases']:
   cfg=c['a'];tr=c['trace'];model=cfg['model']
   if cfg['clock'] not in ('B_O','calls','natural') or (src=='uniform' and model!='visible'):continue
   q=truth[0];t0=score(tr,truth,'return_proxy');tc=t0['tc'];harm=None;events=[]
   for j,r in enumerate(tr):
    t=r['before'];e0,e1=angle(q,[t,r['theta']]);ts=r['arrival']+r['returned'];z=r['trials']
    event=dict(j=j,e0=e0,e1=e1,phase='before' if tc is None or ts<=tc else 'after',band=segment(e0),observed=len(z),fresh=r['fresh'],harm=bool(e1>e0+.05),exit=bool(e0<=1<e1),time=ts)
    if event['harm'] and harm is None:harm=j
    if model=='O':
     event.update(status=r['status'],accepted=r['accepted'],synthesized=r['motion']>0)
    elif z:
     pts=np.array([l[1] for l in z]);L=np.array([l[2] for l in z]);e=angle(q,pts)
     hit=np.where(np.all(pts==np.array(t),axis=1))[0]
     selected=np.flatnonzero([bool(l[-1]) for l in z]);stamp=r.get('solve_at',0)
     event.update(old_index=int(hit[0]) if len(hit) else None,selected=int(selected[-1]) if len(selected) else None)
     if len(selected):assert np.allclose(pts[selected[-1]],r['theta'],rtol=0,atol=1e-7)
     for key,indices in [('all',np.arange(len(z))),('eligible',np.flatnonzero([r.get('budget') is None or stamp+l[5]<r['budget'] for l in z])),('at_return',np.flatnonzero([stamp+l[5]<=r['returned']+1e-7 for l in z]))]:
      if not len(indices):continue
      g=indices[np.argmin(e[indices])];b=indices[np.argmin(L[indices])]
      G=e0-e[g];D=e[b]-e[g];P=e1-e[b];res=abs(D-G+P-e1+e0)
      near=indices[L[indices]-L[b]<=1e-9*(1+abs(L[b]))]
      assert res<=1e-8 and (not len(hit) or hit[0] not in indices or G>=-1e-10)
      event[key]=dict(G=G,D=D,P=P,best=int(g),minimum=int(b),tie_n=len(near),tie_spread=np.ptp(e[near]),residual=res,opportunity=G>.01,unused=G>.01 and e1>=e0-.01,loss_down_error_up=bool(L[b]<L[hit[0]] and e[b]>e0) if len(hit) else None)
    events.append(event)
   out.append(dict(legacy=hashid(cfg),cfg=cfg,first_harm=harm,score=t0,events=events,source=src))
 return dict(rows=out)
