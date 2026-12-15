from store15 import *
from bench import *
import torch,io,gzip,math,textwrap,platform
from torch import nn
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from types import SimpleNamespace
torch.set_num_threads(1)
src=Path('legal_worker.py').read_text()
exec(textwrap.dedent(src[src.index('    def features'):src.index('    for label,width')]))
p=Path('src-core.py').read_text();exec(p[p.index('def project'):p.index('def loss(')])
p=Path('u_worker.py').read_text();exec(p[p.index('def weights'):p.index('def exchange')])
from scipy.stats import rankdata
def ranged(a,key=None):
 b=raw(key or a['key'],f"bytes={a['offset']}-{a['offset']+a['bytes']-1}" if 'offset' in a else None)
 assert sha(b)==a['sha256'];return b
normref=obj('SGR_LINE_A_GRADIENT_BASELINE_RECOVERY_3be5a7428740.json')['checkpoint_and_scales']['A_FORMAL_NORMALIZATION.json']
assert normref['sha256']=='a1cfbe721cfc304dad5a0a1ef7b2b997fd1ae59241ef519c4f5a5387d913d8a3'
norm={k:np.asarray(v) for k,v in json.loads(ranged(normref)).items()}
ck=load('code.json')['dependencies']['legal-frozen-ck']
saved=torch.load(io.BytesIO(read(ck)),weights_only=True,map_location='cpu')['models']
models={}
for label,width in [('F1',5),('F2',7),('F3',8)]:
 for kind in ('BCE','rank','MLP'):
  name=label+kind;model=nn.Sequential(nn.Linear(width,16),nn.ReLU(),nn.Linear(16,2)) if kind=='MLP' else nn.Linear(width,2)
  model.load_state_dict({k[len(name)+1:]:v for k,v in saved.items() if k.startswith(name+'.')});models[name]=model.eval()
cam=obj('SGR_VALIDATION_CAMERA_BINDINGS_fc78387c4482.json')['rows_by_scene']
geo=obj('SGR_VALIDATION_GEOMETRY_RANGE_INDEX_4b30062a18f4.json')
scales=load('template.json')['scales'];bindings=load('packets.json')
radii=np.repeat(np.deg2rad([.01,.1,.5]),13)
results=[];benches=[];eff=[];states=[];sets=[]
for i in (0,6,12,18):
 t=load('tracks.json')[i];c=t['camera'];m=geo['members'][f"2026-11-17-online-spatial-formal/calibration/{t['condition']}/{t['scene']}.json.gz"]
 rec=json.loads(gzip.decompress(ranged(m,geo['archive']['key'])))['records']
 legal=get(load('SGR_IV_LEGAL_GATE_QUEUE_.json')['completed'][str(i)]['artifact'])['frames']['cases']
 mech=get(load('MECHANISM.json')['completed'][str(i)]['artifact'])['frames']['cases']
 for j in [0,19,39]:
  tok=t['tokens'][j];ca=next(x for x in cam[t['scene']] if x['camera']==c and x['token']==tok)
  po=np.array(rec[j]['states'][c]['perturbed_camera2lidar'])
  assert rec[j]['sample_token']==tok
  z=np.load(io.BytesIO(ranged(next(v for path,v in bindings.items() if path.endswith('/'+c+'/'+tok+'.npz')))),allow_pickle=False)
  ids=z['feature_id'];n=len(ids);w=z['weights'][6].astype(float);edges=z['image_edge_xy']
  f=SimpleNamespace(points=(z['xyz']-po[:3,3])@po[:3,:3],intrinsic=np.array(ca['intrinsics']),image_size=ca['size'],tree=cKDTree(edges))
  con=z['delta'][[1,3,5],:26].reshape(39,2,n).transpose(2,0,1).astype(float)
  q=np.column_stack(((con[:,:,0]-con[:,:,1])/(2*radii)/np.repeat(scales['s_a'],13),con.sum(2)/radii**2/np.repeat(scales['s_c'],13)))
  Q=w@q;ts=w*np.linalg.norm(q,axis=1);rank=order(ids,ts)
  def project_at(th,points=None):
   return project(Rotation.from_rotvec(np.asarray(th,float)).inv().apply(f.points if points is None else points),f.intrinsic,*f.image_size)
  def loss(th,ix,pts):
   u,v=project_at(th,pts[ix]);d=f.tree.query(u[v],k=10)[0];return -np.exp(-d*d/162).sum()
  for col,p in enumerate((.025,.05)):
   k=math.ceil(p*n);top=rank[:k];ss=ts[top]
   for mode,lam in [('A',0),('B',0),('C',0),('D',.1),('D',.25),('D',.5),('D',.9),('E',.25),('F',0),('G',.25)]:
    a=w[top]/w[top].mean() if mode=='B' else weights(ss,mode,lam)
    eff.append(dict(i=i,j=j,p=p,mode=mode+str(lam),eta=float(a.sum()**2/(a@a)/k),positive=int(sum(a>0))))
   for rolling in ([False,True] if j else [False]):
    chosen={}
    for name,net in models.items():
     tr=next(x for x in legal if x['model']==name and x['p']==p and x['budget']==.05)['trace'][j]
     th=tr['theta_before'] if rolling else [0.,0.,0.]
     X,v=features(f,np.array(th),name[:2]);u,vis=project_at(th)
     with torch.no_grad():s=net(X)[:,col].numpy()
     idx=order(ids,s);sel=idx[:k];chosen[name]=sel
     if name=='F2MLP' and not rolling:benches.append(dict(i=i,j=j,p=p,**bench(ids,s,vis,k)))
     G=q[sel].sum(0);L=np.linalg.norm;sv=sel[vis[sel]];hit=np.intersect1d(sv,top)
     cand=tr['candidate'];ok=cand is not None and (rolling or j==0)
     def change(ix):return float(loss(cand,ix,f.points)-loss(th,ix,f.points)) if ok else None
     results.append(dict(i=i,j=j,rolling=rolling,name=name,p=p,N=n,V=v,K=k,selected_visible=len(sv),hit=len(np.intersect1d(sel,top)),hit_vis=len(hit),recall=len(np.intersect1d(sel,top))/k,precision_vis=len(hit)/max(1,len(sv)),invalid=1-len(sv)/k,random=min(k,v)/max(v,1)*vis[top].mean(),mean=float(s.mean()),sd=float(s.std()),quantiles=np.percentile(s,[5,50,95]).tolist(),gap=float(s[idx[k-1]]-s[idx[k]]),ties=int((s==s[idx[k-1]]).sum()),invalid_median=float(np.median(s[~vis])),cos=float(G@Q/(L(G)*L(Q))) if L(G)*L(Q)>0 else None,relative=float(L(G-Q)/L(Q)),amp=float(L(G)/L(Q)),gate_delta=change(sel),t2_delta=change(top)))
    for a in chosen:
     for b in chosen:
      if a<b:sets.append([i,j,p,rolling,a,b,len(np.intersect1d(chosen[a],chosen[b]))/len(np.union1d(chosen[a],chosen[b]))])
   for x in mech:
    if x['module']!='U6' or x['ratio']!=p:continue
    tr=x['trace'];z0=tr[j];pts=Rotation.from_rotvec(np.deg2rad([0,z0['shift'],0])).apply(f.points)
    ix=top[::10] if x['perturb']=='weak' and 12<=j<20 else top
    dl=loss(z0['theta'],ix,pts)-loss(tr[j-1]['theta'] if j else [0.,0.,0.],ix,pts)
    states.append([i,j,p,x['kind'],x['perturb'],float(dl),z0['error']-z0['before']])
  print(i,j,n,len(results),flush=True)
  dump('sample.json',dict(checks=checks(),results=results,eff=eff,bench=benches,pairs=sets,states=states,hardware=platform.machine(),numpy=np.__version__))
