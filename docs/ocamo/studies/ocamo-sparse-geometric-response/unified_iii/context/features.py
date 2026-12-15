from run import *
import pickle
from scipy.spatial import KDTree
def physics(f,s):
 v=s['v'];n=int(v.sum());u=s['u'][v]
 b=np.minimum((u/[f.size[0]/4,f.size[1]/3]).astype(int),[3,2])@np.array([1,4])
 J=s['J'];g=s['g']*.5
 H=np.einsum('nij,nik,n->njk',J,J,s['h'].sum(axis=1)/162.)
 totals=np.zeros((12,12));np.add.at(totals,b,np.column_stack([g,H.reshape(n,9)]))
 outside=totals.sum(0)-totals
 valid=(n-np.bincount(b,minlength=12))>=3
 M=outside[:,3:].reshape(12,3,3);mu=np.maximum(1e-8,1e-4*np.trace(M,axis1=1,axis2=2))
 M=M+mu[:,None,None]*np.eye(3)
 inv=np.linalg.inv(M);d=-np.einsum('nij,nj->ni',inv,outside[:,:3])
 d*=np.minimum(1.,.05/np.maximum(1e-12,np.linalg.norm(d,axis=1)))[:,None]
 y=d[b];A=-(g*y).sum(1)-.5*np.einsum('ni,nij,nj->n',y,H,y)
 U=np.einsum('nij,nji->n',inv[b],H)
 c=np.column_stack([np.arcsinh(A),~valid[b],np.log1p(np.maximum(U,0))]);c[~valid[b]]=0,1,0
 assert np.isfinite(c).all()
 return s['designed'][v,:7].copy(),b,c.astype('f')
def prepare(job,paths):
 st=now();tr=job['track'];norm={k:np.array(v) for k,v in json.loads(paths['norm'].read_bytes()).items()}
 geo=json.loads(gzip.decompress(paths['geometry'].read_bytes()))['records']
 with paths['derived'].open('rb') as stream:data=pickle.load(stream)
 saved=[];diag=[];hold=[];t0=geo[0]['states'][tr['camera']]['camera_timestamp']
 for j,tok in enumerate(tr['tokens']):
  assert geo[j]['sample_token']==tok
  g=geo[j]['states'][tr['camera']];pose=np.array(g['perturbed_camera2lidar'])
  ids,X,_,_,V,rank,*_=data[j]
  with np.load(paths['x'+str(j)],allow_pickle=False) as z:
   assert np.array_equal(z['feature_id'],ids) and z['conditions'].tolist()==[tr['condition']]
   edge=z['image_edge_xy'];xyz=(z['xyz']-pose[:3,3])@pose[:3,:3]
  f=NS(ids=ids,x=xyz,K=np.array(job['K'][j]),size=[1600,900],tree=cKDTree(edge))
  s=descr(f,np.zeros(3),norm)
  err=float(np.max(abs(s['designed'][:,:7]-X[:,:7])))
  assert np.array_equal(s['v'],V) and err<1e-4
  x,b,c=physics(f,s);n=len(V)
  r=np.empty(n,int);r[rank]=np.arange(n)
  saved.append((x,b,c,r[V].copy(),n))
  if job['i']>=72:hold.append((ids,xyz,f.K,edge,(g['camera_timestamp']-t0)*1e-6,R.from_matrix(g['injected_Q']).inv().as_rotvec()))
  diag.append(dict(j=j,N=n,valid=len(x),candidates=2,identity=idskey(ids),missing=int(c[:,1].sum()),maxdiff=err))
 return dict(i=job['i'],key=job['key'],cases=[],diag=diag,elapsed=now()-st),pickle.dumps((saved,hold),protocol=5)
