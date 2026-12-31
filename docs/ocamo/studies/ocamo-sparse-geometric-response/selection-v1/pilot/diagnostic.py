"""1B mechanical test only. Solver scales and per-radius response scales are distinct."""
import itertools
from time import perf_counter
import clarabel
import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation as R
from inputs import require

DELTA = np.deg2rad(.01)
RAD = np.deg2rad(np.repeat([.01,.1,.5],13))
def directions():
    # Pilot geometry, deliberately not asserted to be the historical directions.
    v = np.array([a for a in itertools.product((-1,0,1),repeat=3)
                  if any(a) and next(k for k in a if k)>0],float)
    v /= np.linalg.norm(v,axis=1)[:,None]
    return np.tile(v,(3,1))*RAD[:,None]

def outside():
    j = np.arange(16)
    z = (j+.5)/16
    phi = np.pi*(3-np.sqrt(5))*j
    s = np.sqrt(1-z*z)
    v = np.column_stack((s*np.cos(phi),s*np.sin(phi),z))
    return np.vstack([np.deg2rad(r)*v for r in (.005,.05,.25,1.)])

def delta_loss(frame,Z,vec,h):
    return np.stack([h-frame.matrix(Z*R.from_rotvec(sign*vec)).T for sign in (1,-1)])

def columns(diff):
    odd = (diff[0]-diff[1])/(2*RAD[:,None])
    even = (diff[0]+diff[1])/RAD[:,None]**2
    return even, odd

def solve(even,odd,relax=True):
    m = even.shape[1]
    require(m and even.shape==odd.shape and np.isfinite([even,odd]).all(),'bad F4 array')
    def scale(v):
        return max(1e-8,float(np.mean(abs(v),axis=1).max()))
    c,a = scale(even),scale(odd)
    C,A = even/(m*c),odd/(m*a)
    h = DELTA*c/a
    M = sp.csc_matrix(np.vstack([np.c_[-C,np.ones(len(C))],
                       np.c_[A,np.full(len(A),-h)],np.c_[-A,np.full(len(A),-h)]]))
    eq = np.r_[np.ones(m)/m,0.][None]
    z = np.zeros(M.shape[0])
    t_lp=perf_counter()
    lp = linprog(np.r_[np.zeros(m),-1.],M,z,eq,[1.],bounds=[(0.,4.)]*m+[(None,None)],
                 method='highs',options=dict(primal_feasibility_tolerance=1e-9,
                                             dual_feasibility_tolerance=1e-9))
    lp_s=perf_counter()-t_lp
    if not lp.success:
        return {'status':'lp_'+str(lp.status),'lp_s':lp_s},{}
    gamma = float(lp.x[-1])
    I = sp.eye(m+1,format='csc')
    G = sp.vstack([eq,M,I[:m],-I],format='csc')
    P = sp.diags(np.r_[np.full(m,2/m),0.],format='csc')
    rec = dict(status='lp_ok',lp_s=lp_s,gamma_lp=gamma,curve_scale=c,odd_scale=a,variants={})
    floors = dict(strict=gamma-2e-6)
    if relax:
        floors['relaxed'] = max(0.,.9*gamma-2e-6)
    weights = {}
    for label, floor in floors.items():
        b = np.r_[1.,z,np.full(m,4.),np.zeros(m),-floor]
        opts = clarabel.DefaultSettings()
        opts.verbose = False
        opts.max_iter = 200
        opts.max_threads = 1
        t_qp=perf_counter()
        sol = clarabel.DefaultSolver(P,np.zeros(m+1),G,b,
            [clarabel.ZeroConeT(1),clarabel.NonnegativeConeT(len(b)-1)],opts).solve()
        x = np.asarray(sol.x)
        r = rec['variants'][label] = dict(status=str(sol.status),qp_s=perf_counter()-t_qp,floor=floor,accepted=False)
        if not np.isfinite(x).all() or not np.isfinite(sol.r_prim):
            continue
        violation = max(float(np.max(G@x-b)),abs(x[:-1].mean()-1))
        r.update(violation=violation,r_prim=float(sol.r_prim))
        if str(sol.status) not in ('Solved','AlmostSolved') or max(violation,sol.r_prim)>2e-7:
            continue
        w = x[:-1]
        r.update(accepted=True,gamma_qp=float(x[-1]),min_curve=float(np.min(even@w/m)),
                 max_abs_slope=float(np.max(abs(odd@w/m))),rms_uniform=float(np.mean((w-1)**2)**.5))
        weights[label]=w
    return rec,weights

def centers(truth,wrong):
    yield 'G',truth,True
    for radius in (.01,.5,2.,5.):
        for j,k in enumerate('xyz'):
            for sign in (1,-1):
                yield f'{radius:g}{sign:+d}{k}',truth*R.from_rotvec(
                    radius*sign*np.eye(3)[j],degrees=True),radius==.01
    if wrong is not None:
        yield 'blind_competitor',wrong,False

def audit(frame,truth,H,held,wrong,tick):
    # Query G only after the non-privileged candidate rankings are fixed.
    baseline,hG = {},frame.h(truth)
    h_errors = np.degrees((truth.inv()*H).magnitude())
    out = []
    for name,Z,relax in centers(truth,wrong):
        tick()
        started = perf_counter()
        h = frame.h(Z)
        diff = delta_loss(frame,Z,directions(),h)
        even,odd = columns(diff)
        held_d = delta_loss(frame,Z,outside(),h)
        rec,ws = solve(even,odd,relax)
        rec.update(center=name,equal_G_minus_Z=float((hG-h).mean()),
                   equal_two_sided=float(np.mean((held_d.mean(axis=2)>0).all(axis=0))))
        for label,w in ws.items():
            r = rec['variants'][label]
            sides = diff@w/len(w)
            low = .5*RAD**2*(even@w/len(w))-RAD*abs(odd@w/len(w))
            np.testing.assert_allclose(sides.min(axis=0),low,rtol=1e-8,atol=1e-11)
            test = held_d@w/len(w)
            s = w@held
            j = int(s.argmax())
            r.update(min_sides=low.reshape(3,13).min(axis=1).tolist(),
                     held_positive_pairs=int((test>0).all(axis=0).sum()),
                     held_pairs=int(test.shape[1]),G_minus_Z=float(w@(hG-h)/len(w)),
                     selected_h=j if np.ptp(s)>0 else None,
                     selected_error_deg=float(h_errors[j]) if np.ptp(s)>0 else None)
            if name=='G':
                baseline[label]=w
            if label in baseline:
                r['rms_to_G']=float(np.mean((w-baseline[label])**2)**.5)
        rec['seconds']=perf_counter()-started
        out.append(rec)
    return out
