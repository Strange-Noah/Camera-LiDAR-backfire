import json,torch,numpy as np
from pathlib import Path
from pf_backend import Backend,load_frozen
torch.manual_seed(12)
model=load_frozen()
out=dict(keys=len(model.state_dict()),synthetic=True)
def save():Path('smoke.json').write_text(json.dumps(out))
save()
rng=np.random.default_rng(37)
image=rng.normal(size=(3,224,448)).astype('f')
points=rng.uniform((-5,-3,2),(5,3,45),size=(8192,3)).astype('f')
K=np.array([[350,0,224],[0,350,112],[0,0,1.]])
init=np.eye(4)
init[:3,3]=[0.1,0.5,-0.2]
net=Backend(model)
a,b=[net.run(image,points,K,init,lock,191) for lock in [False,True]]
assert len(a)==len(b)==3 and np.isfinite(a[-1][-1]).all()
out['three_step_both']=True
out['first_delta']=float(abs(a[0][0]-b[0][0]).max())
out['center_drift_m']=float(np.linalg.norm(np.linalg.inv(b[-1][-1])[:3,3]-np.linalg.inv(init)[:3,3]))
out['peak_mib']=torch.cuda.max_memory_allocated()/2**20
save()
assert out['center_drift_m']<=1e-6 and out['first_delta']<=1e-5
print(out)
