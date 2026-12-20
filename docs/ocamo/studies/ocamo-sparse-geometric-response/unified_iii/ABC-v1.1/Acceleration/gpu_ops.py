"""Pilot only. Never import from the CPU controller or its production workers."""
import numpy as np,torch
device='cuda:0'
def tensor(x):
 return torch.as_tensor(np.ascontiguousarray(x),device=device)
def corners(points):
 # Retain the original double-precision azimuth, stable order and gap test.
 p=np.asarray(points,float);ring=p[:,4]
 assert p.shape[1]==5 and np.isfinite(p).all() and np.array_equal(ring,np.round(ring)) and ring.min()>=0 and ring.max()<32
 az=np.arctan2(p[:,1],p[:,0]);dist=np.linalg.norm(p[:,:3],axis=1)
 ids=np.lexsort((az,ring));ids=ids[dist[ids]>0]
 ids=ids[np.bincount(ring[ids].astype(int),minlength=32)[ring[ids].astype(int)]>=17]
 ids=ids[np.r_[True,(np.diff(ring[ids])!=0)|(np.diff(az[ids])>1e-12)]]
 assert len(ids)>0
 labels=ring[ids].astype(int);counts=np.bincount(labels,minlength=32)
 off=(counts.cumsum()-counts)[labels];length=counts[labels]
 shift=lambda k:off+(np.arange(len(ids))-off+k)%length
 gaps=np.flatnonzero(np.mod(az[ids[shift(1)]]-az[ids],2*np.pi)>.1)
 coords=tensor(np.c_[dist[ids],np.clip(p[ids,3]/255.,0,1)])
 offsets=tensor(off);sizes=tensor(length)
 ranges=torch.arange(len(ids),device=device)-offsets
 nbr=offsets[:,None]+(ranges[:,None]+torch.arange(-5,6,device=device))%sizes[:,None]
 w=coords[nbr];mask=tensor(((-np.arange(-5,6)*np.exp(-np.arange(-5,6)**2/2))[::-1].copy()))
 denom=(w*w).sum(dim=1).sqrt()
 r=(w*mask[None,:,None]).sum(dim=1).abs()/denom.clamp_min(1e-300)
 keep=r>tensor(np.array([.01,.05]))
 for k in (1,2):
  for s in (-k,k):keep&=r>=r[nbr[:,s+5]]
 for s in (-3,3):keep[:,1]&=r[:,1]>=r[nbr[:,s+5],1]
 near=coords[nbr[:,[4,5,6]],0]
 pick=torch.where(near<coords[:,0:1]-.5,near,torch.inf).argmin(dim=1)
 anyclose=(near<coords[:,0:1]-.5).any(dim=1)
 sel=nbr[torch.arange(len(ids),device=device),torch.where(anyclose,pick,1)+4]
 result=torch.stack([keep[:,0].long(),keep[:,1].long(),sel],dim=1).cpu().numpy()
 chosen=result[result[:,:2].any(axis=1),2]
 ii=np.unique(ids[np.r_[chosen,gaps,shift(1)[gaps]]])
 return p[ii,:3],ii,dict(range=int(result[:,0].sum()),intensity=int(result[:,1].sum()),gap=2*len(gaps))
def maps(f):
 import cv2
 # Keep OpenCV's precise Euclidean transform and grayscale for parity.
 gray=cv2.cvtColor(f.image,cv2.COLOR_BGR2GRAY).astype('f')/255
 g=tensor(gray).double()
 v=torch.nn.functional.pad(g[None,None],(1,1,1,1),mode='reflect')[0,0]
 xdif=v[:,2:]-v[:,:-2];ydif=v[2:]-v[:-2]
 grad=torch.stack([xdif[:-2]+2*xdif[1:-1]+xdif[2:],ydif[:,:-2]+2*ydif[:,1:-1]+ydif[:,2:]],2)
 mag=(grad*grad).sum(2).sqrt();unit=grad/mag[...,None].clamp_min(1e-12)
 mask=np.ones(gray.shape,np.uint8);x,y=f.xy.T.astype(int);mask[y,x]=0
 dist=np.minimum(cv2.distanceTransform(mask,cv2.DIST_L2,cv2.DIST_MASK_PRECISE),64)/64
 m,u=mag.cpu().numpy(),unit.cpu().numpy()
 sign=np.where(u[y,x,0]!=0,u[y,x,0],u[y,x,1])
 return u[y,x]*np.where(sign<0,-1.,1.)[:,None],dist,m,u
def predict(m,x):
 with torch.no_grad():
  u=tensor(np.clip((x-m[1])/m[2],-8,8).astype('f'))
  return m[0](u).double().cpu().numpy()
class Gate:
 def __init__(self,net):
  import copy
  self.model=copy.deepcopy(net).to(device);self.base=net.base
 def __call__(self,X,b,c,m,lag,previous):
  net=self.model;h=net.mid(tensor(X))
  if self.base==2:
   idx=tensor(b);j=torch.nn.functional.one_hot(idx.long(),12).T.float()
   n=j.sum(1)[:,None].clamp_min(1.)
   mean=(j@h)/n;std=((j@((h-mean[idx])**2))/n).sqrt()
   peak=torch.full_like(mean,-torch.inf).scatter_reduce_(0,idx[:,None].expand_as(h).long(),h,reduce='amax')
   a,d=net.mod(torch.cat([mean,std,peak],1)[idx]).chunk(2,1)
   h=torch.relu(h*(1+torch.tanh(a))+d)
  else:assert self.base==0
  return net.out(h).cpu(),m,None
def objective(f,pts,w,t):
 from scipy.spatial.transform import Rotation as R
 z=tensor(pts)@tensor(R.from_rotvec(t).as_matrix());p=z@tensor(f.K.T);u=p[:,:2]/p[:,2:3]
 u=u[(z[:,2]>0)&(u[:,0]>=0)&(u[:,1]>=0)&(u[:,0]<f.size[0])&(u[:,1]<f.size[1])]
 # Query by bounded tiles, using double precision direct differences.
 edges=tensor(f.tree.data);out=[]
 for part in u.split(128):
  dd=torch.cdist(part,edges,compute_mode='donot_use_mm_for_euclid_dist')
  out.append(dd.topk(10,largest=False,sorted=True).values)
 return u.cpu().numpy(),torch.cat(out).cpu().numpy()
