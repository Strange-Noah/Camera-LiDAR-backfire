"""LS-0, private Kaggle CPU. This is an offline audit, never an online model."""
from lsgeo import *
from lsrun import unpack
from collections import Counter
from scipy.spatial.distance import cdist
def rigid_alt(a):
 m=np.eye(4);m[:3,:3]=R.from_quat(np.roll(a['rotation'],-1)).as_matrix();m[:3,3]=a['translation'];return m
def cal(a):
 l,el,ec,c=a
 return np.linalg.solve(rigid_alt(el)@rigid_alt(l),rigid_alt(ec)@c)
def assert_tolerance(a,b):
 assert np.allclose(a,b,atol=1e-5,rtol=1e-5)
def injected():
 caught=[]
 for n,a,b in [('columns',np.eye(2),np.eye(2)[:,::-1]),('row',np.arange(3),np.roll(np.arange(3),1)),('inverse',R.from_rotvec([.1,.2,.3]).as_matrix(),R.from_rotvec([.1,.2,.3]).inv().as_matrix())]:
  try:assert_tolerance(a,b)
  except AssertionError:caught.append(n)
 assert len(caught)==3
 return caught+['incumbent']
def fitcheck(a,paths,norm,models):
 from sgr_pilot import order
 cache=pickle.loads(paths['derived'].read_bytes());hist=pickle.loads(paths['saved'].read_bytes())[0]
 geo=unpack(paths['geometry'])['records'];tr=a['track'];rows=[]
 with np.load(paths['cache'],allow_pickle=False) as z:
  ends=np.r_[0,np.cumsum(z['counts'])];ids=z['feature_ids'];teacher=z['teacher'];q=np.c_[z['odd']/z['scale_a'],z['even']/z['scale_c']]
  sc=teacher*np.linalg.norm(q,axis=1)
 lengths=[len(cache),len(hist),len(geo)]
 assert len(tr['tokens'])==len(hist)==40 and len(cache)>=40
 assert len(set(tr['tokens']))==40
 # Geometry can cover a longer source scene. Require exact ordered window.
 assert [r['sample_token'] for r in geo[:40]]==tr['tokens']
 for j,token in enumerate(tr['tokens']):
  g=geo[j];assert token==g['sample_token']
  pose=np.array(g['states'][tr['camera']]['perturbed_camera2lidar'])
  fid,X,_,_,v,rank=cache[j][:6];y,b,c,r,n=hist[j]
  with np.load(paths['x'+str(j)],allow_pickle=False) as z:
   assert np.array_equal(z['feature_id'],fid) and n==len(fid)==len(np.unique(fid))
   f=NS(ids=fid,x=(z['xyz']-pose[:3,3])@pose[:3,:3],K=np.array(a['K'][j]),size=[1600,900],tree=tree(z['image_edge_xy']))
  sl=slice(ends[j],ends[j+1]);sid=ids[sl];u=np.argsort(sid);p=u[np.searchsorted(sid[u],fid)]
  assert np.array_equal(fid,sid[p]) and np.array_equal(np.sort(rank),np.arange(n))
  idx=order(fid,sc[sl][p]);inverse=np.argsort(idx)
  rev=np.arange(n)[::-1];back=rev[order(fid[rev],sc[sl][p][rev])]
  assert np.array_equal(idx,back)
  s=channels(f,np.zeros(3),norm);val,bin_,ctx=physics(f,s)
  assert np.array_equal(v,s['v']) and np.array_equal(b,bin_)
  err=float(abs(val-y).max());assert_tolerance(val,y);assert_tolerance(c,ctx)
  row=dict(frame=j,rank_delta=int((idx!=rank).sum()),stored_rank_delta=int((r!=np.argsort(rank)[v]).sum()),label_delta=sum(int(((inverse[v]<math.ceil(p*n))!=(r<math.ceil(p*n))).sum()) for p in [.025,.05]),max_cache=float(abs(s['designed']-X[:,:7]).max()),max_input=err,identity=idskey(fid),visible=int(v.sum()))
  rows.append(row)
 return dict(lengths=lengths,rows=rows,ok=not any(v['label_delta'] or v['stored_rank_delta'] for v in rows))
def direct(f,points,t,w):
 a=points@R.from_rotvec(t).as_matrix();h=a@f.K.T
 with np.errstate(divide='ignore',invalid='ignore'):uv=h[:,:2]/h[:,2:]
 use=(a[:,2]>0)&(uv>=0).all(1)&(uv<f.size).all(1)
 d,_=f.tree.query(uv[use],k=10,eps=0)
 return -float(np.sum(np.exp(-np.square(d)/162)*w[use,None],dtype=np.float64))
def score_set(f,s,m,net):
 sc,_=predict(f,s,net);w,_=weightmap(sc,'W1-raw')
 return sc,w
def check_tracks(a,paths,norm,models):
 x=unpack(paths['trace']);g=unpack(paths['geometry'])['records'];q=unpack(paths['truth'])['truth']
 assert x['input']==a['track']['tokens']
 heads={c['a']['model']:c['trace'] for c in x['cases'] if c['a']['p']==1 and not c['a']['lag'] and c['a']['clock']=='calls'}
 rows=[];problems=[];tt=np.zeros(3)
 for j,tok in enumerate(x['input']):
  pack=a['packets'][j];K=np.array(a['camera'][j]['intrinsics']);assert tok==pack['token']==g[j]['sample_token']
  state=g[j]['states'][a['track']['camera']];pose=cal(pack['motion']);Q=np.array(state['injected_Q'])
  assert pack['time']==state['camera_timestamp'] and pack['lidar']==state['timestamp']
  clean=next((np.array(state[k]) for k in ['clean_camera2lidar','camera2lidar','true_camera2lidar','nominal_camera2lidar'] if k in state),None)
  details=dict(j=j,keys=list(state) if not j else [],independent_clean=clean is not None)
  if clean is None:
   clean=pose.copy();clean[:3,:3]=pose[:3,:3]@Q.T
  star=pose[:3,:3].T@clean[:3,:3]
  details['gt_err']=float((R.from_matrix(star).inv()*R.from_rotvec(q[j])).magnitude())
  assert np.allclose(star,Q.T,rtol=0,atol=1e-7) and details['gt_err']<=1e-7
  obs=(paths['im'+str(j)].read_bytes(),paths['pc'+str(j)].read_bytes(),K,pack['motion'])
  f=front(obs)[0];f.x=(f.pts-f.pose[:3,3])@f.pose[:3,:3]
  assert np.max(abs(f.pose-pose))<1e-7
  with np.load(paths['x'+str(j)],allow_pickle=False) as z:
   ids=z['feature_id'];edge=z['image_edge_xy'];xyz=z['xyz']
  details.update(identity=idskey(ids),id_match=np.array_equal(f.ids,ids),point_match=np.array_equal(f.pts,xyz),edge_order=np.array_equal(edge,f.xy),edge_set=np.array_equal(edge[np.lexsort((edge[:,0],edge[:,1]))],f.xy))
  if not all(details[n] for n in ('id_match','edge_set','point_match')):problems.append([j,'input'])
  cleanxyz=(f.pts-clean[:3,3])@clean[:3,:3]
  corrected=f.x@star
  details['clean_depth_xyz']=float(abs(cleanxyz-corrected).max())
  t0,t1=tree(f.xy,'old'),tree(f.xy)
  details['states']=[]
  for m in ['zero','C0','C2','C3']:
   z=None if m=='zero' else heads[m][j];t=tt if z is None else np.array(z['before'])
   f.tree=t0;s=descr(f,t,norm);v=s['v'];i=np.flatnonzero(v);f.tree=t1;u=channels(f,t,norm)
   assert np.array_equal(v,u['v'])
   d=s['d'];id_diff=(s['j']!=u['j']).any(1)
   rec=dict(model=m,n=len(i),distance1=int((d[:,0]==d[:,1]).sum()),distance10=int((d[:,9]==d[:,10]).sum()),neighbor_diff=int(id_diff.sum()),x_diff=int((s['designed'][:,:7]!=u['designed']).any(1).sum()))
   if not j:
    sel=np.arange(min(4,len(i)));p=s['u'][v][sel]
    sq=cdist(p,f.xy,metric='sqeuclidean')
    _,li=neighbors(t1,p,True)
    for a0,b0 in zip(sq,li):assert np.array_equal(b0,np.lexsort((f.xy[:,0],f.xy[:,1],a0))[:11])
   if z is not None:
    f.tree=t0;sc,w=score_set(f,s,m,models[m]);f.tree=t1;su,wu=score_set(f,u,m,models[m])
    points=f.x[v];trials=z['trials'];T=[np.array(row[1]) for row in trials];old=np.array([row[2] for row in trials])
    L=np.array([direct(f,points,h,w) for h in T])
    U=L if np.array_equal(w,wu) else np.array([direct(f,points,h,wu) for h in T])
    delta=float(np.max(abs(L-old)/(1+abs(old))))
    chosen=np.array(z['theta']);wrong=bool(np.linalg.norm(chosen-T[np.argmin(L)])>1e-7)
    rec.update(weight_diff=int((w!=wu).sum()),score_diff=int((sc!=su).sum()),first_old=bool(np.array_equal(t,T[0])),loss_delta=delta,winner_change=bool(np.linalg.norm(T[np.argmin(L)]-T[np.argmin(U)])>1e-7),legacy_diff=wrong,pose_hash=idskey(chosen),weight_sha=idskey(w))
    if delta>1e-9 or wrong or rec['winner_change']:problems.append([j,m,delta,wrong,rec['winner_change']])
   details['states'].append(rec)
  rows.append(details)
 return dict(rows=rows,problems=problems,ok=not problems)
def execute(a,paths):
 if a["stage"]=="clean":return independent(a,paths)
 cv2.setNumThreads(1)
 norm={k:np.asarray(v) for k,v in json.loads(paths['norm'].read_bytes()).items()}
 fit=unpack(paths['fit']);models={k:load_net(v|dict(schema=schema(norm)),norm) for k,v in fit['models'].items()}
 control=controls() if a['i']==0 else {}
 with threadpool_limits(limits=1):
  ans=(fitcheck if a['stage']=='traincheck' else check_tracks)(a,paths,norm,models)
 return ans|dict(schema=schema(norm),controls=control,injected=injected())
def independent(a,paths):
 from motion import rows
 wanted={(tok,cam) for t in a['tracks'] for tok in t['tokens'] for cam in ('LIDAR_TOP',t['camera'])}
 data={}
 for r in rows(paths['sample_data']):
  k=r['sample_token'],r['filename'].split('/')[-2]
  if k in wanted and r['is_key_frame']:
   assert k not in data;data[k]=r
 assert set(data)==wanted
 def readtypes(key):
  ids={v[key+'_token'] for v in data.values()}
  return {r['token']:r for r in rows(paths[key]) if r['token'] in ids}
 cal=readtypes('calibrated_sensor');ego=readtypes('ego_pose')
 def frame(d):return rigid_alt(ego[d['ego_pose_token']])@rigid_alt(cal[d['calibrated_sensor_token']])
 out=[]
 for i,t in enumerate(a['tracks']):
  geo=unpack(paths['g'+str(i)])['records']
  for j,token in enumerate(t['tokens']):
   v=geo[j]['states'][t['camera']];l=data[token,'LIDAR_TOP'];c=data[token,t['camera']]
   assert c['timestamp']==v['camera_timestamp'] and l['timestamp']==v['timestamp']
   clean=np.linalg.solve(frame(l),frame(c));pert=np.array(v['perturbed_camera2lidar'])
   target=pert[:3,:3].T@clean[:3,:3];q=np.array(v['injected_Q'])
   e=float(np.max(abs(target-q.T)));d=float(np.max(abs(pert[:3,3]-clean[:3,3])))
   assert e<1e-7 and d<1e-7
   out.append(dict(i=i,j=j,e=e,d=d,clean=clean.tolist(),truth=R.from_matrix(target).as_rotvec().tolist()))
 return dict(rows=out,ok=len(out)==960)
