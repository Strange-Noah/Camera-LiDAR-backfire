"""SGR physical selector primitives, evaluated without a truth pose or weights."""
import numpy as np
from scipy.spatial.transform import Rotation
from phase_ii.line_b.derivatives import feature_derivatives

from sgr_pilot import order

RATIOS=(.01,.05,.10,.20,.50,1.)
ENVELOPES=(.5,1.,2.,5.,10.)

def visibility_envelopes(frame, center):
    """Only reject when a necessary visibility inequality is impossible."""
    current=Rotation.from_rotvec(center).inv().apply(frame.points)
    normals=frame.normals
    dots=current@normals.T
    bounds=np.linalg.norm(normals,axis=1)
    eps=128*np.finfo(float).eps
    radii={str(v):np.deg2rad(v) for v in ENVELOPES}
    # The exponential on so(3) is nonexpansive with this rotvec norm.
    radii['native_box']=min(np.pi,float(np.linalg.norm(np.abs(center)+np.deg2rad(18.))))
    out={}
    for name,radius in radii.items():
        delta=(2*np.sin(radius/2)+eps)*frame.norms[:,None]*bounds
        upper=dots+delta+eps*(np.abs(current)@np.abs(normals).T+delta+1.)
        out[name]=~np.any(upper<0,axis=1)
    return out


def score_frame(evaluator, frame, center, sigma, *, include, return_derivatives=False):
    center=np.asarray(center,dtype=np.float64)
    include=set(include)
    visible,loss,distances,neighbors=evaluator.terms(frame,center)
    current=Rotation.from_rotvec(center)
    points=current.inv().apply(frame.points)
    scores={}
    if 'loss' in include:
        scores['current_loss']=abs(loss)
    if 'nearest' in include:
        s=np.zeros(len(points))
        s[visible]=np.exp(-distances[visible,0]**2/(2*sigma**2))
        scores['nearest_edge']=s
    if 'analytical' in include or return_derivatives:
        gradient=np.zeros((len(points),3))
        hessian=np.zeros((len(points),3,3))
        if visible.any():
            _,gradient[visible],hessian[visible]=feature_derivatives(
                points[visible],frame.intrinsic,frame.tree.data[neighbors[visible]])
        scores['gradient_norm']=np.linalg.norm(gradient,axis=1)
        scores['hessian_norm']=np.linalg.norm(hessian,axis=(1,2))
    if 'probe' in include:
        combined=[]
        for angle in (.1,.5):
            r=np.deg2rad(angle)
            probes=[]
            for axis in np.eye(3):
                positive=evaluator.terms(frame,(current*Rotation.from_rotvec(r*axis)).as_rotvec())[1]-loss
                negative=evaluator.terms(frame,(current*Rotation.from_rotvec(-r*axis)).as_rotvec())[1]-loss
                probes.append(((positive-negative)/(2*r),(positive+negative)/(r*r)))
            vector=np.column_stack([column for pair in probes for column in pair])
            combined.append(vector)
            scores[f'probe_{angle:g}deg']=vector
        scores['probe_dual']=np.column_stack(combined)
    if return_derivatives:
        return visible, scores, gradient, hessian
    return visible,scores


def matched_recall(ids, rankings, eligible_masks, truth, seeds):
    """Use GT quantities only here, after all physical selections are formed."""
    truth=np.asarray(truth,dtype=np.float64)
    n=len(ids)
    if len(truth)!=n or np.any(truth<0.) or not np.isfinite(truth).all():
        raise ValueError('Invalid privileged response target')
    total=float(truth.sum())
    top=order(ids,truth)
    random={seed:order(ids,np.zeros(n),seed) for seed in seeds}

    def row(idx):
        k=len(idx)
        if not k: return {'count':0,'status':'EMPTY'}
        best=float(truth[top[:k]].sum())
        got=float(truth[idx].sum())
        return {'count':k,'mass_recall':got/total if total else None,
                'relative_capture':got/best if best else None}

    out={name:{str(r):row(idx[:int(np.ceil(r*n))]) for r in RATIOS}
         for name,idx in rankings.items()}
    out.update({f'random_{seed}':{str(r):row(idx[:int(np.ceil(r*n))]) for r in RATIOS}
                for seed,idx in random.items()})
    for name,mask in eligible_masks.items():
        idx=np.flatnonzero(mask)
        out[name]={'natural':row(idx),'matched_random':{str(seed):row(ranks[:len(idx)]) for seed,ranks in random.items()}}
    return out
