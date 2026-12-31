"""Offline only: compare designated anchors with identical probe geometry."""
import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog
import clarabel

def fit(even,odd,delta=.01):
    """Inputs are unscaled per-feature directional responses from the same extractor."""
    m=even.shape[1]
    assert m and delta>0 and even.shape==odd.shape and np.isfinite([even,odd]).all()
    def scale(v):return max(1e-8,np.mean(abs(v),axis=1).max())
    c,a=scale(even),scale(odd)
    C,A=even/(m*c),odd/(m*a)
    h=np.radians(delta)*c/a
    mat=np.vstack([np.c_[-C,np.ones(len(C))],np.c_[A,np.full(len(A),-h)],
                   np.c_[-A,np.full(len(A),-h)]])
    z=np.zeros(len(mat))
    eq=np.r_[np.ones(m)/m,0.][None]
    lp=linprog(np.r_[np.zeros(m),-1.],mat,z,eq,[1.],
               bounds=[(0.,4.)]*m+[(None,None)],method='highs',
               options=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    if not lp.success:return dict(status='lp_'+str(lp.status))
    gamma=float(lp.x[-1])
    N=m+1
    P=sp.diags(np.r_[np.full(m,2/m),0.],format='csc')
    I=sp.eye(N,format='csc')
    G=sp.vstack([eq,mat,I[:m],-I],format='csc')
    b=np.r_[1., z,np.full(m,4.),np.zeros(m),2e-6-gamma]
    settings=clarabel.DefaultSettings()
    settings.verbose=False
    settings.max_iter=200
    sol=clarabel.DefaultSolver(P,np.zeros(N),G,b,
        [clarabel.ZeroConeT(1),clarabel.NonnegativeConeT(len(b)-1)],settings).solve()
    x=np.asarray(sol.x)
    violation=max(float(np.max(G@x-b)),abs(x[:-1].mean()-1))
    if str(sol.status) not in ('Solved','AlmostSolved') or sol.r_prim>2e-7 or violation>2e-7:
        return dict(status='qp_'+str(sol.status),residual=violation)
    w=x[:-1]
    response=w*np.sqrt((C*C).sum(0)+(A*A).sum(0))
    q=int(np.ceil(.05*m))
    return dict(status='ok',gamma=gamma,raw_margin=c*gamma,weights=w,
                mass=float(np.sort(response)[-q:].sum()/response.sum()) if response.sum()>0 else None,
                equal_mass=float(np.sort(np.linalg.norm(np.vstack([C,A]),axis=0))[-q:].sum()/
                np.linalg.norm(np.vstack([C,A]),axis=0).sum()) if np.any(C) or np.any(A) else None)

def anchors(probes,held,anchor_slots):
    """No selection using held-out outcomes. Reusable for archived and randomized anchors."""
    assert len(probes)==len(anchor_slots) and held.ndim==2 and np.isfinite(held).all()
    out=[]
    for pair,slot in zip(probes,anchor_slots):
        rec=fit(*pair)
        if rec['status']=='ok':
            w=rec.pop('weights')
            val=w@held
            rec.update(winner=int(val.argmax()),anchor_deficit=float(val.max()-val[slot]))
        out.append(rec)
    return out
