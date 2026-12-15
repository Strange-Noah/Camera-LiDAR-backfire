"""Compare legal candidate decisions after relabeling. Synthetic smoke check without teacher files."""
from run import *
import pickle,tempfile,subprocess
from pathlib import Path
from architecture import suite
from learn import Net
def check():
 rng=np.random.default_rng(1213)
 fs=[NS(x=np.c_[rng.normal(0,.1,(400,2)),np.ones(400)],ids=rng.permutation(400),K=np.array([[450.,0,350],[0,450,150],[0,0,1]]),edge=rng.uniform([0,0],[700,300],(350,2)),size=[700,300],time=.5*j) for j in range(3)]
 cfgs=suite('D3',20.,3);net=Net('D3',20261127).eval()
 nets={(n,20261127):net for n in ['geom','dense','head']}
 nets['F2',20261127]=Net('F2',20261127).eval();nets['aux']=torch.nn.Linear(16,1)
 scale={k:np.vstack([np.zeros(n),np.ones(n)]) for k,n in [('XS',14),('XJ',15),('XV',15)]}
 labels=np.array([[0.,.02*j,0.] for j in range(len(fs))])
 def evaluate(labels):
  inp=pickle.dumps((fs,cfgs,nets,scale),protocol=5)
  paths=[Path(__file__).parent]+[Path(p).resolve() for p in sys.path if p.endswith('joint/deps')]
  with tempfile.TemporaryDirectory() as work:
   env={'PYTHONPATH':os.pathsep.join(map(str,paths)),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','HOME':work,'PATH':os.defpath}
   p=subprocess.run([sys.executable,str(paths[0]/'isolate.py')],cwd=work,env=env,input=inp,stdout=subprocess.PIPE,check=True)
   a=pickle.loads(p.stdout)
  sig=[];err=[]
  for c in a:
   for j,r in enumerate(c['trace']):
    sig.append([r.get('identity'),r['theta'].tolist(),[q[:4] for q in r['trials']]])
    err.append(np.linalg.norm(r['theta']-labels[j]))
  return hashid(sig),hashid(err)
 x,y=evaluate(labels)
 u,v=evaluate(labels[::-1])
 assert x==u and y!=v
 print(json.dumps(dict(conditions=len(cfgs),frames=len(fs),same=x,changed_offline=y!=v,source='synthetic array test only')))
if __name__=='__main__':check()
