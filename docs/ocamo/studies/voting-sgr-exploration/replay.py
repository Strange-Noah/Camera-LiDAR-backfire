"""Read-only, label-free re-ranking of V0.2 traces and aligned SGR point banks."""
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation

def norm(x):
    s=x.sum(axis=-1,keepdims=True)
    return np.divide(x,s,out=np.zeros_like(x,dtype=float),where=s>0)

def consensus(p,group):
    """Other groups' excess support over flat support, excluding this entire group."""
    group=np.unique(group,return_inverse=True,axis=0)[1].reshape(-1)
    m=np.zeros((group.max()+1,p.shape[1]))
    np.add.at(m,group,p)
    m=norm(m)
    other=norm(np.maximum(0,m.sum(axis=0)-m[group]))
    return np.maximum(0, np.sum(p*(other-1/p.shape[1]),axis=1))

def methods(x,group,frame,seed,ratio=.05,current=None):
    """x: source by distinct candidate peak. Rows that never voted have score zero."""
    x=np.asarray(x,float)
    if not (x.ndim==2 and x.shape[1] and np.isfinite(x).all() and (x>=0).all()):
        raise ValueError('nonnegative finite scores required')
    n,k=x.shape
    assert len(group)==len(frame)==n and 0<ratio<=1
    frame=np.asarray(frame)
    p=norm(x)
    if not n:return {'full':np.zeros(k)},{}
    agree=consensus(p,group)
    cross=consensus(p,frame)
    spread=x.std(axis=1)
    rng=np.random.default_rng(seed)
    # Same data-independent tie order across all selectors; a random set also
    # acts as a negative control. Each selector gets the same number of rows.
    tie=rng.random(n)
    selectors=dict(random=tie,spread=spread,agree=agree,joint=agree*spread,
                   other_frame=cross*spread)
    q=max(1,int(np.ceil(n*ratio)))
    take={name:np.lexsort((tie,-value))[:q] for name,value in selectors.items()}
    scores=dict(full=x.sum(0),unit_budget=p.sum(0),one_pass=agree@x,
                latest=x[frame==(np.max(frame) if current is None else current)].sum(0))
    for name,ids in take.items():
        # Reapply original raw support after selection. Fallback to a tied score
        # for an all-zero reliability vector; never count a randomly chosen winner.
        scores[name]=x[ids].sum(0) if np.any(selectors[name]>1e-14) else np.zeros(k)
    return scores,take

def from_trace(z):
    """A row is a matched source primitive; several rows may refer to one physical object."""
    arm=z['states']['C']
    order=np.asarray(arm['rank'],int)
    labels=np.asarray(arm['peaks'],int)
    reps=order[labels[order]==order]
    assert len(reps) and reps[0]==arm['leader']
    ids=np.asarray(z['pools']['C'],int)[reps]
    v=z['traces']['all']
    ptr=v['ptr']
    assert np.array_equal(v['index'],np.arange(len(v['index'])))
    data=[v['chosen'][ptr[h]:ptr[h+1]] for h in ids]
    keys=sorted({tuple(map(int,row[:3])) for edges in data for row in edges})
    lookup={key:i for i,key in enumerate(keys)}
    x=np.zeros((len(keys),len(reps)))
    for j,edges in enumerate(data):
        for e in edges:
            x[lookup[tuple(map(int,e[:3]))],j]+=float(e[5])
    assert np.allclose(x.sum(axis=0),np.asarray(arm['table'])[reps,0],atol=1e-9,rtol=1e-9)
    return np.asarray(z['U'])[ids],x,np.array(keys,dtype=int).reshape(-1,3),reps

def decide(z,blind_id):
    bank,x,keys,reps=from_trace(z)
    seed=int.from_bytes(hashlib.sha256(f'{blind_id}/{z["t"]}'.encode()).digest()[:8],'big')
    scores,_=methods(x,keys,keys[:,0],seed,current=len(z['raw'])-1)
    if not len(keys):
        scores={n:np.zeros(len(bank)) for n in
                ('full','unit_budget','one_pass','latest','random','spread','agree','joint','other_frame')}
    scores['old_geometry_on_C']=np.asarray(z['states']['C']['table'])[reps,1]
    # 'full' uses the archived C tie rule (cost then angle then ID). For
    # exploratory alternatives, report ties and no evidence, preserving denominators.
    winners={'C':0}
    for k,s in scores.items():
        top=np.flatnonzero(s.max()-s<1.e-12)
        winners[k]=int(top[0]) if len(top)==1 and s.max()>1.e-14 else None
    return dict(t=int(z['t']),bank=bank.tolist(),votes=len(keys),winner=winners,
                candidates=len(bank),selected=int(np.ceil(len(keys)*.05)))

def predict(records,blind_id):
    out=[decide(r,blind_id) for r in records]
    assert [x['t'] for x in out]==list(range(40))
    return out

def evaluate(rows,truth):
    """Offline only. The correct rotation never enters predict or the candidate bank."""
    out=[]
    for r in rows:
        d=Rotation.from_matrix(np.asarray(r['bank'])@np.asarray(truth).T).magnitude()*180/np.pi
        for name,w in r['winner'].items():
            out.append(dict(t=r['t'],arm=name,near=bool(d.min()<=1),fine=bool(d.min()<=.5),
                unique=w is not None,hit=bool(w is not None and d[w]<=1),
                fine_hit=bool(w is not None and d[w]<=.5),regret=float(d[w]-d.min()) if w is not None else None,
                error=float(d[w]) if w is not None else None))
    return out

def point_bank(selection,held,group,frame,seed):
    """Transfer only selected masks to disjoint OCaMo candidates. GT used separately."""
    assert len(selection)==len(held)==len(group) and len(selection)>0
    scores,take=methods(selection,group,frame,seed)
    return {a:held[ids].sum(axis=0) if np.any(scores[a]>0) else np.zeros(held.shape[1])
            for a,ids in take.items()} | {'full':held.sum(axis=0)}

def accumulate(physical_bank,scores):
    """A common absolute SO(3) bank is mandatory. Each input row scores one frame."""
    physical_bank=np.asarray(physical_bank)
    assert physical_bank.ndim==4 and np.array_equal(physical_bank,
        np.broadcast_to(physical_bank[0],physical_bank.shape))
    s=np.asarray(scores)
    assert s.shape==physical_bank.shape[:2] and np.isfinite(s).all()
    return np.cumsum(s,axis=0)
