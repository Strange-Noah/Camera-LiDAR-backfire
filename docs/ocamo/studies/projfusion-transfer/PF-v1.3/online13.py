"""PF-v1.3. One causal trajectory per Tracker. Worker has no true camera pose."""
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter
from typing import Literal
import numpy as np
from PIL import Image

CHANNELS=('CAM_FRONT','CAM_FRONT_RIGHT','CAM_FRONT_LEFT','CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT')
ARMS=('6D','3D')
CROPS=('current','initial')

def validate(T,tol=1e-6):
    T=np.asarray(T,dtype=np.float64)
    return (T.shape==(4,4) and np.isfinite(T).all() and
            np.max(np.abs(T[3]-[0,0,0,1]))<=tol and
            np.max(np.abs(T[:3,:3].T@T[:3,:3]-np.eye(3)))<=tol and
            abs(np.linalg.det(T[:3,:3])-1)<=tol)

def inv(T):
    T=np.asarray(T,dtype=np.float64)
    if not validate(T): raise ValueError("invalid rigid transform")
    H=np.eye(4)
    H[:3,:3]=T[:3,:3].T
    H[:3,3]=-H[:3,:3]@T[:3,3]
    return H

def apply(T,p):
    return np.asarray(p,dtype=np.float64)@T[:3,:3].T+T[:3,3]

def paired_seed(scene,camera,token,condition,purpose):
    h=sha256()
    for field in ('PF-v1.1',scene,camera,token,condition,purpose):
        raw=field.encode('utf-8')
        h.update(len(raw).to_bytes(4,'big')+raw)
    return int.from_bytes(h.digest()[:16],'big')

def motion(A,GL,GC):
    if not validate(GL):raise ValueError('invalid scan pose')
    return inv(A)@inv(GC)@GL@A

def preprocess(rgb,K):
    W,H=rgb.size
    K=np.asarray(K,dtype=np.float64)
    if K.shape!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0:
        raise ValueError('bad intrinsics')
    if not np.allclose(K[2],[0,0,1]) or max(abs(K[0,1]),abs(K[1,0]))>1e-8:
        raise ValueError('unsupported intrinsics')
    scaled=np.diag([448/W,224/H,1.])@K
    image=rgb.convert('RGB').resize((448,224),Image.Resampling.BILINEAR)
    a=np.asarray(image,dtype=np.float32).transpose(2,0,1)/np.float32(255.)
    a=(a-np.array([.485,.456,.406],dtype='f')[:,None,None])/np.array([.229,.224,.225],dtype='f')[:,None,None]
    return np.ascontiguousarray(a),scaled

def select(pts,X,K,seed):
    wide=K.copy()
    wide[:2,2]*=2.5
    project=apply(X,pts)@wide.T
    x,y,z=project.T
    ids=np.flatnonzero((z>0)&(x>=0)&(x<1120*z)&(y>=0)&(y<560*z))
    count=len(ids)
    if count:
        g=np.random.Generator(np.random.PCG64(seed))
        ids=g.permutation(ids)
        if count<8192:
            ids=np.r_[ids,g.choice(ids,8192-count,replace=True)]
    return ids[:8192],count

@dataclass(frozen=True)
class Frame:
    sample: str
    camera: str
    lidar_us: int
    camera_us: int
    xyz: np.ndarray
    rgb: Image.Image
    K: np.ndarray
    M: np.ndarray
    crop_seed: int
    model_seed: int

@dataclass(frozen=True)
class Shared:
    sample: str
    camera: str
    lidar_us: int
    camera_us: int
    K: np.ndarray
    image: np.ndarray
    points: np.ndarray
    M: np.ndarray

@dataclass(frozen=True)
class Prepared(Shared):
    crop_seed: int
    model_seed: int

def shared(f):
    if f.xyz.ndim!=2 or f.xyz.shape[1]!=3 or len(f.xyz)==0 or not np.isfinite(f.xyz).all():
        raise ValueError('bad scan')
    if not validate(f.M):raise ValueError('motion')
    image,K=preprocess(f.rgb,f.K)
    points=apply(f.M,f.xyz)
    motion_mat=np.array(f.M,copy=True)
    for a in (image,K,points,motion_mat):a.flags.writeable=False
    return Shared(f.sample,f.camera,f.lidar_us,f.camera_us,K,image,points,motion_mat)

class Tracker:
    def __init__(self,backend,camera,initial,arm:Literal['3D','6D'],crop:Literal['initial','current']):
        if (arm not in ARMS or crop not in CROPS or camera not in CHANNELS or not validate(initial)):
            raise ValueError('bad task')
        self.backend,self.camera,self.arm,self.crop=backend,camera,arm,crop
        self.initial=np.asarray(initial,dtype=np.float64).copy()
        self.initial.flags.writeable=False
        self.X=self.initial.copy()
        self.first=None
        self.last_us=None
        self.ready_us=0
        self.seen=set()

    def update(self,f):
        return advance([self],[f])[0]

    def _frame(self,f):
        tic=perf_counter()
        if f.camera!=self.camera or (self.last_us is not None and f.camera_us<=self.last_us):
            raise ValueError('channel mismatch or order')
        if f.sample in self.seen or not validate(f.M) or min(f.lidar_us,f.camera_us)<=0:
            raise ValueError('invalid or duplicate frame')
        if isinstance(f,Prepared):
            image,K,points=f.image,f.K,f.points
            t1=perf_counter()
        else:
            if f.xyz.ndim!=2 or f.xyz.shape[1]!=3 or not len(f.xyz) or not np.isfinite(f.xyz).all():
                raise ValueError('bad scan')
            image,K=preprocess(f.rgb,f.K)
            t1=perf_counter()
            points=apply(f.M,f.xyz)
        before=self.X.copy()
        screening=before if self.crop=='current' else self.initial
        ids,n=select(points,screening,K,f.crop_seed)
        t2=perf_counter()
        status='NO_POINTS'
        steps=[]
        after=before
        if n:
            status='OK'
            steps=yield (image,points[ids].astype('f'),K,before.copy(),self.arm=='3D',f.model_seed)
            # An invalid frame is transactional. Never commit a valid prefix of a failed frame.
            prev=before
            for raw,delta,X in steps:
                if not np.isfinite(raw).all() or not validate(delta) or not validate(X):
                    status='INVALID_UPDATE'
                    break
                if np.max(np.abs(X-delta@prev))>1e-7:
                    raise ArithmeticError('update is not left-composed')
                if self.arm=='3D' and np.linalg.norm(inv(X)[:3,3]-inv(self.initial)[:3,3])>1e-6:
                    raise ArithmeticError('optical center moved')
                prev=X
            if status=='OK':
                if len(steps)!=3:raise ArithmeticError('incomplete step trace')
                after=prev.copy()
        t3=perf_counter()
        self.X=after.copy()
        if self.first is None:self.first=after.copy()
        self.seen.add(f.sample)
        self.last_us=f.camera_us
        self.ready_us=max(self.ready_us,f.lidar_us,f.camera_us)
        return dict(token=f.sample,camera=f.camera,arm=self.arm,crop=self.crop,status=status,
            before=before,after=after,frozen=self.first.copy(),steps=steps,
            screening_X=screening.copy(),initial_projection=self.initial@f.M,
            corrected_projection=after@f.M,frozen_projection=self.first@f.M,
            raw_count=len(points),visible=n,duplicate_rate=(1-min(n,8192)/8192 if n else None),
            sample_hash=sha256(ids.astype('<i8').tobytes()).hexdigest(),
            camera_us=f.camera_us,lidar_us=f.lidar_us,delta_us=f.camera_us-f.lidar_us,
            earliest_us=self.ready_us,elapsed_ms=[(t1-tic)*1e3,(t2-t1)*1e3,(t3-t2)*1e3])

def advance(trackers,frames):
    """Advance independent trajectories once. Shared backend, separate states."""
    if len(trackers)!=len(frames) or len(set(map(id,trackers)))!=len(trackers):
        raise ValueError('must have one frame per distinct tracker')
    if not trackers:return []
    backend=trackers[0].backend
    if any(t.backend is not backend for t in trackers):
        raise ValueError('mixed backends')
    running=[]
    out=[None]*len(trackers)
    snapshots=[(t.X,t.first,t.last_us,t.ready_us,t.seen.copy()) for t in trackers]
    try:
        for i,(t,f) in enumerate(zip(trackers,frames)):
            job=t._frame(f)
            try:item=next(job)
            except StopIteration as finished:out[i]=finished.value
            else:running.append((i,job,item))
        if running:
            items=[t[2] for t in running]
            tic=perf_counter()
            if len(items)>1 and hasattr(backend,'run_many'):
                results=backend.run_many(items)
            else:results=[backend.run(*it) for it in items]
            ms=(perf_counter()-tic)*1e3
            if len(results)!=len(items):raise ArithmeticError('batch output count')
            for (i,job,_),steps in zip(running,results):
                try:job.send(steps)
                except StopIteration as finished:out[i]=finished.value
                else:raise ArithmeticError('unexpected second request')
                out[i]['backend_batch_ms']=ms
                out[i]['backend_batch_size']=len(items)
        return out
    except BaseException:
        for t,state in zip(trackers,snapshots):
            t.X,t.first,t.last_us,t.ready_us,t.seen=state
        raise
