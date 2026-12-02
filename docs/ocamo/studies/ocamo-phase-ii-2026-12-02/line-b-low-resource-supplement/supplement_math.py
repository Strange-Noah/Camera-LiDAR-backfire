"""Acceptance of the frozen full Hessian, coordinate convention and trust step."""
import inspect,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from phase_ii.common import atomic_json,file_digest
from phase_ii.line_b.derivatives import feature_derivatives,native_response,finite_difference,Response
from phase_ii.line_b.search import _trust_step,trust_region,LIMIT
from phase_ii.line_b.realtime import DeadlineReached

def loss(points,k,edges):
    u=points@k.T
    d=u[:,:2,None].transpose(0,2,1)/u[:,2,None,None]-edges
    return float(-np.exp(-np.square(d).sum(2)/162).sum())
k=np.diag([220.,235.,1.]);k[:2,2]=[120,110]
points=np.array([[1.,.4,12.],[-1.2,.8,8.],[2.,-.9,14.]])
theta=np.array([.11,-.08,.06]);rotation=Rotation.from_rotvec(theta)
current=rotation.inv().apply(points)
u=current@k.T
edges=u[:,None,:2]/u[:,None,2:]+np.array([[[-2.,3.],[1.,1.],[5.,-2.]]])
_,g,h=feature_derivatives(current,k,edges)
right=Response(g.sum(0),h.sum(0),'frozen branch')
objective=lambda t:loss(Rotation.from_rotvec(t).inv().apply(points),k,edges)
results={}
for local in (True,False):
    exact=right if local else native_response(theta,right)
    fd=finite_difference(objective,theta,h=1e-5,full=True,right=local)
    metric=dict(gradient_relative=float(np.linalg.norm(exact.gradient-fd.gradient)/np.linalg.norm(exact.gradient)),
      hessian_relative=float(np.linalg.norm(exact.hessian-fd.hessian)/np.linalg.norm(exact.hessian)),
      offdiag_frobenius=float(np.linalg.norm(exact.hessian-np.diag(np.diag(exact.hessian)))))
    assert metric['gradient_relative']<1e-5 and metric['hessian_relative']<1e-4 and metric['offdiag_frobenius']>0
    results['right' if local else 'native']=metric
for H in (np.diag([1.,2.,3.]),np.diag([-1.,2.,3.])):
    g=np.array([0.,1.,0.]);d=_trust_step(g,H,.04)
    assert np.linalg.norm(d)<=.04+1e-12 and g@d+.5*d@H@d<0
class Quadratic:
    def right_model(self,t,*_):
        return t,np.eye(3)
log=[];calls=[]
def scored(t):
    assert np.max(np.abs(t))<=LIMIT
    calls.append(t.tolist());return float(t@t/2)
trust_region(Quadratic(),scored,np.array([.1,0.,0.]),1,'current',log)
assert any(x['status']=='accepted' for x in log)
assert all(x['ratio']>=.1 for x in log if x['status']=='accepted')
def expired(t):
    raise DeadlineReached('audit simulated expired meter')
try:trust_region(Quadratic(),expired,np.zeros(3),1,'current',[])
except DeadlineReached:pass
else:raise AssertionError('deadline was swallowed')
atomic_json(Path(sys.argv[1]),dict(finite_difference=results,quadratic_decisions=log,
    eligible_calls=len(calls),deadline_propagates=True,
    trust_source_sha256=file_digest(Path(inspect.getfile(trust_region))),
    derivative_source_sha256=file_digest(Path(inspect.getfile(feature_derivatives)))))
