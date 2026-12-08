"""Independent elastic-LP certificates for frozen F4 constraints."""
import numpy as np
from scipy.optimize import linprog


def certify(odd,even,selected,delta,*,background=False):
    n=len(odd)
    selected=np.asarray(selected,dtype=int)
    m=len(selected)
    if m==0 or delta<=0:
        raise ValueError('A nonempty subset and positive bias tolerance are required')
    pool=np.ones(n,dtype=bool); pool[selected]=False
    population=(odd,even) if background else (odd[selected],even[selected])
    a0,c0=(max(1e-8,float(np.mean(abs(x),axis=0).max())) for x in population)
    normalizer=n if background else m
    aa=odd.T/(normalizer*a0)
    cc=even.T/(normalizer*c0)
    a,c=aa[:,selected],cc[:,selected]
    ba,bc=(aa[:,pool].sum(axis=1),cc[:,pool].sum(axis=1)) if background else (np.zeros(len(a)),np.zeros(len(c)))
    beta=np.deg2rad(delta)*c0/a0
    b=np.r_[bc,-ba,ba]
    mat=np.column_stack((np.vstack((-c,a,-a)),np.repeat([1.,-beta,-beta],len(a))))
    mass=np.r_[np.full(m,1./m),0.,0.]
    objective=np.r_[np.zeros(m+1),1.]
    opts={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,'time_limit':12.}
    
    def solve(mask,cap):
        lhs=mat[mask]; rhs=b[mask]
        if not len(lhs): raise ValueError('No constraint left to diagnose')
        at_uniform=lhs[:,:m]@np.ones(m)-rhs
        upper=max(0.,float(at_uniform.max()))+1e-10
        # The following bounds contain some elastic optimum; opposite bias
        # rows establish the lower limit and curvature the upper limit.
        boxes=[(0.,cap)]*m
        has_curvature=bool(np.any(mask[:len(a)]))
        has_bias=bool(np.any(mask[len(a):]))
        natural_top=float(np.max(abs(bc))+m*np.max(abs(c))+upper)
        lower=-upper/beta if has_bias else -natural_top-1/beta
        top=natural_top if has_curvature else (float(np.max(abs(ba))+m*np.max(abs(a)))+upper)/beta+1
        A=np.column_stack((lhs,-np.ones(len(lhs))))
        lp=linprog(objective,A_ub=A,b_ub=rhs,A_eq=mass[None],b_eq=[1.],
                   bounds=boxes+[(lower,top),(0.,upper)],method='highs',options=opts)
        if not lp.success:
            return {'solver_status':int(lp.status),'verified_lower':None,'observed_upper':None}
        lam=np.maximum(-lp.ineqlin.marginals,0.)
        mu=-float(lp.eqlin.marginals[0])
        coeff=objective+lam@A+mu*mass
        low=np.r_[np.zeros(m),lower,0.]
        high=np.r_[np.full(m,cap),top,upper]
        products=np.minimum(coeff*low,coeff*high)
        estimate=float(products.sum()-lam@rhs-mu)
        scale=max(1.,float(np.sum(abs(products))+abs(lam)@abs(rhs)+abs(mu)),
                  float((abs(objective)+lam@abs(A)+abs(mu)*abs(mass))@np.maximum(abs(low),abs(high))))
        lower_bound=estimate-128*np.finfo(float).eps*scale
        w=np.clip(lp.x[:m],0.,cap)
        gap=m-w.sum()
        if gap:
            room=(cap-w) if gap>0 else w
            w+=room*(gap/room.sum())
        x=np.r_[w,lp.x[m]]
        verified_upper=float(max(0.,np.max(lhs@x-rhs)))
        return {'solver_status':0,'verified_lower':lower_bound,'observed_upper':verified_upper,
                'weight_mass_residual':float(abs(w.sum()-m)), 'gamma_bounds':[lower,top],
                'elastic_lower_for_infeasibility':bool(lower_bound>2e-7),
                'dual_inequality_multipliers':lam.tolist(),'dual_mass_multiplier':mu,
                'proof_roundoff_allowance':128*np.finfo(float).eps*scale}
    k=len(a)
    baseline=solve(np.ones(3*k,dtype=bool),4.)
    checks={'frozen':baseline,
            'without_bias_constraints':solve(np.r_[np.ones(k,bool),np.zeros(2*k,bool)],4.),
            'without_curvature_constraints':solve(np.r_[np.zeros(k,bool),np.ones(2*k,bool)],4.),
            'without_weight_cap':solve(np.ones(3*k,dtype=bool),float(m))}
    return {'population':n,'retained':m,'bias_scale':a0,'curvature_scale':c0,'elastic_certificates':checks,
            'direction_coverage':{'odd_coordinate_count':k,
                'odd_coordinates_without_both_signs':int(np.sum((a.min(axis=1)>=0)|(a.max(axis=1)<=0))),
                'odd_rank':int(np.linalg.matrix_rank(a)), 'even_rank':int(np.linalg.matrix_rank(c))},
            'original_constraints_unchanged':True}
