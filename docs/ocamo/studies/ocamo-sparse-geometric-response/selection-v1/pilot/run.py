"""Bounded integration pilot. No new account, compute or storage provisioning."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','BLAS_NUM_THREADS','OPENBLAS_NUM_THREADS',
            'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[key]='1'
if hasattr(os,'sched_getaffinity'):
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
import argparse
from pathlib import Path
import platform
from time import time, perf_counter
import sys
import json
from inputs import N,download,require,encode,sha,REG
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
orig = ROOT.parent/'original.py'
if not orig.exists():
    orig=ROOT.parents[1]/'unified_iii'/'original.py'
require(sha(orig.read_bytes())=='16e9b2f75ec883b3d597229d9209bbcc8d1ad6d831a22d94b6b7e77eea56524b',
        'unverified original.py')
sys.path.insert(0,str(orig.parent))
import original
require(Path(original.__file__).resolve()==orig.resolve(),'wrong project module')
import cv2
cv2.setNumThreads(1)
import numpy as np
from scipy.spatial import KDTree
import pybobyqa
from scipy.spatial.transform import Rotation as R
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from importlib.metadata import version
from check_design import generate, scores, medoid
from diagnostic import audit

LIMIT=np.deg2rad(18)
D,H = [R.from_rotvec(np.vstack(generate(shift)),degrees=True) for shift in (.5,0)]
B = np.r_[np.zeros((1,3)),np.eye(3)*np.deg2rad(.5),-np.eye(3)*np.deg2rad(.5),
          np.eye(3)*.05,-np.eye(3)*.05]
def err(P,Q):
    return np.degrees((P.inv()*Q).magnitude())

class Frame:
    def __init__(self,data):
        pts,T,K,edges,ids=data
        self.x = (pts-T[:3,3])@T[:3,:3]
        self.ids = np.asarray(ids)
        self.K,self.tree = K,KDTree(edges)
        require(len(pts)>0 and np.isfinite(self.x).all() and np.isfinite(K).all(),'bad inputs')
        self.calls=0
        for t in (B[0],B[2],B[-1]):
            direct=original.loss(self.tree,pts,T,K,(900,1600),t)
            np.testing.assert_allclose(-self.h(R.from_rotvec(t)).sum(),direct,rtol=2e-8,atol=1e-6)
    def uv(self,r):
        return original.project(r.inv().apply(self.x),self.K,1600,900)
    def h(self,r):
        self.calls+=1
        uv,v=self.uv(r)
        out=np.zeros(len(v))
        d=self.tree.query(uv[v],k=10)[0]
        out[v]=np.exp(-d*d/162).sum(axis=1)
        return out
    def matrix(self,r):
        a=np.empty((len(self.x),len(r)))
        for j,p in enumerate(r):
            a[:,j]=self.h(p)
        return a

def winner(x):
    if x is None or len(x)<2 or np.ptp(x)==0:
        return None
    return int(x.argmax())

def peaks(score):
    keep=[]
    if winner(score) is not None:
        for i in np.argsort(-score,kind='stable'):
            if not keep or np.all(err(D[i],D[keep])>=1):
                keep.append(int(i))
                if len(keep)==8:
                    break
    return keep

def topmask(a,ids):
    w=np.zeros(len(a))
    if np.any(a>0):
        w[np.lexsort((ids,-a))[:int(np.ceil(.05*len(a)))]]=1.
    return w

def peak_strength(f,Z):
    r=Z*R.from_rotvec(B[1:7])
    return np.maximum(0.,f.h(Z)-f.matrix(r).mean(axis=1))

def proxy(f,ix,bank,cols,history):
    uv,_=f.uv(R.identity())
    xy=np.floor(uv[ix]/[400,300]).astype(int)
    group=xy.sum(axis=1)%2
    cuts=[np.flatnonzero(group==j) for j in range(2)]
    refs=[winner(cols[x].sum(axis=0)) if len(x) else None for x in cuts]
    w={}
    if all(r is not None for r in refs):
        b=[peak_strength(f,bank[r])[ix] for r in refs]
        for key,off in [('self',0),('cross',1)]:
            u=np.zeros(len(ix))
            for i,c in enumerate(cuts):
                p=b[i^off][c]
                if not np.any(p>0):
                    break
                u[c]=p/p.mean()
            else:
                w[key]=u
    y=winner(cols.sum(axis=0))
    if y is not None:
        for key,Z in [('present',bank[y]),('past',history)]:
            if Z is not None:
                u=peak_strength(f,Z)[ix]
                if u.sum()>0:
                    w[key]=u/u.mean()
    return y,w

def inspect_frame(f,prior,i):
    _,v=f.uv(R.identity())
    ix=np.flatnonzero(v)
    require(len(ix)>0,'no visible point')
    begin=perf_counter()
    x=f.matrix(D)[ix]
    y=f.matrix(H)
    visible=y[ix]
    bank_s=perf_counter()-begin
    keep=peaks(x.sum(axis=0))
    weights={'all':np.ones(len(ix))}
    ids=f.ids[ix]
    rnd=np.random.default_rng(np.random.SeedSequence([20261219,1,72,i,0]))
    random=np.zeros(len(ix))
    random[rnd.permutation(len(ix))[:int(np.ceil(len(ix)*.05))]]=1
    weights['random']=random
    for label,sub in [('near',x[:,:56]),('wide',x[:,56:]),('peaks',x[:,keep])]:
        if sub.shape[1]>=2:
            for j,a in enumerate(scores(sub).T):
                weights[label+str(j+1)]=topmask(a,ids)
    current,wp=proxy(f,ix,D,x,prior)
    weights.update(wp)
    pred={k:winner(w@visible) for k,w in weights.items()}
    base=visible.mean(axis=0)
    return dict(n=len(ix),bank_s=bank_s,winners=pred,support={k:int((w>0).sum()) for k,w in weights.items()},
                peaks=keep,current=current,prior_available=prior is not None),base,y

def temporal(history):
    x=np.asarray(history[-5:])
    wins=[winner(v) for v in x]
    valid=[j for j in wins if j is not None]
    ans=dict(mean=winner(x.mean(axis=0)),median=winner(np.median(x,axis=0)),
             rank=winner(-rankdata(-x,method='average',axis=1).mean(axis=0)),medoid=None)
    if valid:
        center=medoid(H[valid])
        ans['medoid']=int(err(center,H).argmin())
    return ans

def move(f,start,method):
    _,v=f.uv(start)
    ix=np.flatnonzero(v)
    if not len(ix):
        return start,dict(decision='NO_RESULT',calls=0)
    w=np.ones(len(ix))
    if method=='sd':
        bank=start*R.from_rotvec(B)
        bank=bank[np.max(abs(bank.as_rotvec()),axis=1)<=LIMIT]
        if len(bank)<2:
            return start,dict(decision='NO_RESULT',calls=0)
        w=topmask(scores(f.matrix(bank)[ix])[:,0],f.ids[ix])
        if not np.any(w):
            return start,dict(decision='NO_RESULT',calls=0)
    trace=[]
    def obj(x):
        require(len(trace)<12 and np.max(abs(x))<=LIMIT+1e-12,'solver limits')
        r=R.from_rotvec(x)
        value=-float(f.h(r)[ix]@w)
        trace.append((r,value))
        return value
    sol=pybobyqa.solve(obj,start.as_rotvec(),bounds=(-LIMIT*np.ones(3),LIMIT*np.ones(3)),
        rhobeg=.05,rhoend=1e-6,maxfun=12,do_logging=False)
    require(len(trace)>0 and err(trace[0][0],start)<1e-8 and sol.flag>=0,'invalid solve')
    best=winner(-np.array([v for _,v in trace]))
    r=start if best is None else trace[best][0]
    return r,dict(calls=len(trace),flag=int(sol.flag),
                  decision='NO_RESULT' if best is None else 'KEEP' if err(r,start)<1e-8 else 'MOVE')

def experiment(frames,truth,tick,emit):
    history,ys=[],[]
    poses=dict(all=R.identity(),sd=R.identity())
    require(len(frames)==N,'expected exactly six frames')
    for i,data in enumerate(frames):
        tick()
        start=perf_counter()
        f=Frame(data)
        # Every baseline in static diagnostics has the original identity start.
        valid=[j for j in ys[-5:] if j is not None]
        prior=medoid(D[valid]) if valid else None
        rec,x,y=inspect_frame(f,prior,i)
        history.append(x)
        rec.update(frame=i,window=temporal(history),static_s=perf_counter()-start)
        ys.append(rec['current'])
        rec['closed']={}
        for method in poses:
            before=perf_counter()
            poses[method],log=move(f,poses[method],method)
            log.update(kernel_s=perf_counter()-before,pose=poses[method].as_rotvec().tolist())
            rec['closed'][method]=log
        rec['score_calls']=f.calls
        emit('blind',rec)
        if i==0:
            first_frame=f
            first_held=y
            frozen=rec['peaks']
    tick()
    bad=next((D[j] for j in frozen if err(truth,D[j])>1+1e-8),None)
    rows=audit(first_frame,truth,H,first_held,bad,tick)
    emit('offline',dict(competitor=bad is not None,rows=rows))
    return len(rows)

def synthetic():
    gen=np.random.default_rng(132)
    K=np.array([[880.,0,800],[0,880,450],[0,0,1.]])
    truth=R.from_rotvec([1.5,-.8,.5],degrees=True)
    data=[]
    for _ in range(N):
        px=gen.uniform([180,340],[1420,840],(112,2))
        rays=np.c_[px,np.ones(len(px))]@np.linalg.inv(K).T
        pts=truth.apply(rays*gen.uniform(3,50,(len(px),1)))
        offsets=np.c_[np.arange(-5,6),np.zeros(11)]
        xy=np.unique(np.round((px[:,None]+offsets).reshape(-1,2)),axis=0)
        data.append((pts,np.eye(4),K,xy,np.arange(len(pts))))
    return data,truth

def main():
    p=argparse.ArgumentParser()
    op=p.add_mutually_exclusive_group(required=True)
    op.add_argument('--synthetic',action='store_true')
    op.add_argument('--grant',type=Path)
    p.add_argument('--digest')
    p.add_argument('--stop-at',type=int)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.synthetic:
        end=time()+120
    else:
        require(args.digest and args.stop_at and 0<args.stop_at-time()<=1320,'worker deadline required')
        end=args.stop_at
    def tick():
        require(time()<end,'pilot deadline')
    def emit(kind,obj):
        tick()
        target=args.out/(kind+str(obj.get('frame',''))+'.json')
        tmp=target.with_suffix('.partial')
        with tmp.open('xb') as f:
            f.write(encode(obj))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,target)
    args.out.mkdir(mode=0o700,exist_ok=False)
    t=perf_counter()
    cpu='unknown'
    if Path('/proc/cpuinfo').exists():
        cpu=next((v.split(':',1)[1].strip() for v in Path('/proc/cpuinfo').read_text().splitlines()
                  if v.startswith('model name') and ':' in v),'unknown')
    meta=dict(cpu_model=cpu,affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else [],
              source_sha256={f.name:sha(f.read_bytes()) for f in
                   [Path(__file__),ROOT/'inputs.py',ROOT/'diagnostic.py',orig,ROOT.parent/'check_design.py']},
              type='synthetic' if args.synthetic else 'train_inner_72_first_six',
              registration=None if args.synthetic else REG,python=platform.python_version(),
              versions={n:version(n) for n in ['numpy','scipy','clarabel','Py-BOBYQA']},
              opencv=cv2.__version__,hardware=platform.machine(),historical_parity=False,
              official_science=False,scope='one technical pilot; synthetic directions, no T2 scales')
    emit('start',meta)
    with threadpool_limits(1):
        frames,truth=synthetic() if args.synthetic else download(args.grant,args.digest)
        m=experiment(frames,truth,tick,emit)
    emit('complete',dict(frames=N,centers=m,elapsed=perf_counter()-t,
                          outputs={f.name:sha(f.read_bytes()) for f in sorted(args.out.glob('*.json'))}))
    print(json.dumps(dict(frames=N,centers=m,source=meta['type'])))
if __name__=='__main__':
    main()
