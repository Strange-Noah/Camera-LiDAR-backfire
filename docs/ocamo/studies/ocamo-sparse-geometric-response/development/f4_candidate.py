"""Independent candidate for the frozen F4 numerical two-stage problem."""

import numpy as np
from scipy.optimize import linprog
from scipy import sparse

DELTAS = (0., .01, .05, .1, .25)

def solve(odd, even, delta, archived):
    import clarabel

    odd = np.asarray(odd, dtype=np.float64).T
    even = np.asarray(even, dtype=np.float64).T
    m = odd.shape[1]
    assert odd.shape == even.shape and m > 0
    assert np.isfinite(odd).all() and np.isfinite(even).all()
    c_scale = max(1e-8, np.mean(np.abs(even), axis=1).max())
    a_scale = max(1e-8, np.mean(np.abs(odd), axis=1).max())
    c, a = even / (m * c_scale), odd / (m * a_scale)
    bias = np.deg2rad(delta) * c_scale / a_scale
    inequalities = np.column_stack((np.vstack((-c, a, -a)),
                                    np.repeat([1., -bias, -bias], len(c))))
    eq = np.r_[np.full(m,1/m),0.]
    obj = np.r_[np.zeros(m),-1.]
    n_rows = len(inequalities)
    primary = linprog(obj,A_ub=inequalities,b_ub=np.zeros(n_rows),A_eq=eq[None],
                      b_eq=[1.],bounds=[(0,4)]*m+[(None,None)],method='highs',
                      options={'primal_feasibility_tolerance':1e-9,
                               'dual_feasibility_tolerance':1e-9,'time_limit':12.})
    result = {'primary_status':int(primary.status),'primary_iterations':int(primary.nit),
              'curvature_scale':float(c_scale),'bias_scale':float(a_scale),'delta_deg':delta}
    if not primary.success:
        return result,None
    gamma = primary.x[-1]
    floor = gamma - 2e-6
    selector = sparse.eye(m,m+1,format='csc')
    A = sparse.vstack([eq[None],inequalities,selector,-selector,obj[None]],format='csc')
    rhs = np.r_[1.,np.zeros(n_rows),np.full(m,4.),np.zeros(m),-floor]
    settings=clarabel.DefaultSettings()
    settings.verbose=False
    settings.tol_feas=settings.tol_gap_abs=settings.tol_gap_rel=1e-9
    settings.time_limit=12.
    settings.max_threads=1
    quadratic=sparse.diags(np.r_[np.full(m,2/m),0.],format='csc')
    solver=clarabel.DefaultSolver(quadratic,np.zeros(m+1),A,rhs,
       [clarabel.ZeroConeT(1),clarabel.NonnegativeConeT(len(rhs)-1)],settings)
    output=solver.solve()
    sol=np.asarray(output.x)
    y=np.asarray(output.z)
    residual=A@sol-rhs
    grad=quadratic@sol+A.T@y
    weights=sol[:-1]
    primal=float(max(abs(residual[0]),np.max(residual[1:]),0.))
    primary_cert=float(max(np.max(inequalities@primary.x),abs(eq@primary.x-1.),
                           -np.min(primary.x[:-1]),np.max(primary.x[:-1])-4,0.))
    def target(w):
        upper=float(min(c@w))
        lower=float(max(abs(a@w))/bias) if bias>0 else None
        return {'achieved_curvature_scaled':upper,'minimum_gamma_from_bias_scaled':lower,
                'mean_square':float(np.mean(w*w)),
                'mass_residual':float(abs(np.mean(w)-1)),
                'bias_violation_at_achieved_curvature_scaled':float(max(0.,max(abs(a@w))-bias*upper))}
    result.update(primary_gamma=float(gamma*c_scale),primary_gamma_scaled=float(gamma),
        positive_strength=bool(gamma>4e-6),primary_primal_residual=primary_cert,
        primary_primal_dual_gap=float(abs(primary.fun-(primary.eqlin.marginals[0]+
                                                     4*primary.upper.marginals[:-1].sum()))),
        secondary_gamma_scaled=float(sol[-1]),secondary_status=str(output.status),
        secondary_iterations=int(output.iterations),secondary_tolerance=1e-9,
        secondary_primal_residual=primal,secondary_dual_residual=float(np.max(np.abs(grad))),
        secondary_dual_sign_violation=float(max(0.,-min(y[1:]))),
        secondary_gap=float(abs(output.obj_val-output.obj_val_dual)),
        secondary_gap_to_primary_gamma_scaled=float(gamma-sol[-1]),
        archive=target(np.asarray(archived)) if archived is not None else None,
        reconstruction=target(weights))
    if archived is not None:
        result['weight_rms_delta']=float(np.sqrt(np.mean((weights-archived)**2)))
        result['weight_max_delta']=float(np.max(np.abs(weights-archived)))
    qualified=str(output.status) in ('Solved','AlmostSolved') and primal<=2e-7
    return result,weights if qualified else None
