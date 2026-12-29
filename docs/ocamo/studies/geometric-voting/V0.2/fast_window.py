"""Cache one previous candidate set per observation, never across trajectories."""
import numpy as np
from collections import Counter
from fusion import measure,matches
from cloudio import ensure
stats=Counter()

def merge(old,new,idx,mask):
    # Preserve exact per-pose row order and the source dictionary order used by the audit.
    result={}
    for k,a in old.items():
        b=new[k] if new is not None else None
        if k in ('visible','status'):
            v=np.empty((len(idx),*a.shape[1:]),a.dtype)
            v[mask]=a[idx[mask]]
            if b is not None:v[~mask]=b[idx[~mask]]
        else:
            ensure(k in ('lines','canny','segments'),'unknown measure')
            def offsets(x):
                return np.searchsorted(x[:,0],np.arange(int(x[-1,0])+2)) if len(x) else [0]
            pa=offsets(a);pb=offsets(b) if b is not None else [0]
            blocks=[]
            for j,hit in zip(idx,mask):
                x,p=(a,pa) if hit else (b,pb)
                blocks.append(x[p[j]:p[j+1]] if j+1<len(p) else x[:0])
            v=np.concatenate(blocks)
            v[:,0]=np.repeat(np.arange(len(idx)),[len(t) for t in blocks])
        result[k]=v
    return result

def geometry(f,U):
    keys=[x.tobytes() for x in U]
    old=getattr(f,'_recent',None)
    lookup=old[0] if old else {}
    idx=np.array([lookup.get(k,-1) for k in keys],dtype=np.int64)
    hit=idx>=0
    stats['geometry']+=len(U);stats['reuse']+=int(hit.sum())
    if not hit.any():raw=measure(f,U)
    elif hit.all() and len(lookup)==len(keys) and np.array_equal(idx,np.arange(len(U))):raw=old[1]
    else:
        idx[~hit]=np.arange((~hit).sum())
        raw=merge(old[1],None if hit.all() else measure(f,U[~hit]),idx,hit)
    f._prior_pairs=old[2] if old else {}
    f._keys=keys
    f._recent=({k:i for i,k in enumerate(keys)},raw,{})
    return raw

def selected(f,x,n,name,ids):
    # Per-frame assignment is independent of the other poses. Preserve global
    # indices for score(), including arbitrary non-contiguous pool order.
    keys=f._keys
    prev=f._prior_pairs.get(name,{})
    save=f._recent[2][name]={}
    slots=[None]*n
    needed=[]
    for h in ids:
        k=keys[h]
        if k in prev:slots[h]=prev[k]
        else:needed.append(h)
    stats['iterations']+=n;stats['pruned']+=n-len(ids)
    stats['matched_from_cache']+=len(ids)-len(needed)
    if needed:matches(f,x,n,name,requested=needed,dest=slots)
    for h in ids:
        ensure(slots[h] is not None,'missing match')
        save[keys[h]]=slots[h]
    if name=='all':f._prior_pairs={}
    return slots
