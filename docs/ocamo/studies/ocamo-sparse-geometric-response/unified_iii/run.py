from core import *
import gzip,io,sys,platform,warnings
from types import SimpleNamespace as NS
from scipy import __version__ as sci
from physical import physical_descriptors
warnings.filterwarnings('ignore',category=RuntimeWarning,module='pybobyqa')
def oldnets(file):
 d=torch.load(file,map_location='cpu',weights_only=True)['models'];nets={}
 for name in models:
  n=len(cols(name));nn=torch.nn
  m=nn.Sequential(nn.Linear(n,16),nn.ReLU(),nn.Linear(16,2)) if name.endswith('MLP') else nn.Linear(n,2)
  m.load_state_dict({k[len(name)+1:]:v for k,v in d.items() if k.startswith(name+'.')});nets[name]=m.eval()
 return nets
def zcol(x,norm):
 a=[]
 for k in ('XS','XJ','XV'):
  v=x[k];mu,sd=norm[k][:,:v.shape[1]]
  a.extend([np.where(np.isfinite(v),(v-mu)/sd,0.),~np.isfinite(v)])
 return np.column_stack(a).astype('f')
def fromcache(X,sem):
 ix=([0,1,56,61,64,7,8,32,33,34] if sem=='legacy' else [0,1,58,63,66,7,8,34,35,36])
 return X[:,ix]
def audit(frames,nets,norm,cache):
 with np.load(cache) as z:
  assert z['x0'].shape[1]==53
  a={k:z['module_'+k] for k in ['XS','XJ','XV']}
  assert [x.shape[1] for x in a.values()]==[14,15,15]
  ids=z['feature_ids'];off=np.r_[0,z['counts'].cumsum()]
 rows=[]
 for j,f in enumerate(frames):
  sl=slice(off[j],off[j+1]);ix=np.argsort(ids[sl]);idx=ix[np.searchsorted(ids[sl][ix],f.ids)]
  assert np.array_equal(ids[sl][idx],f.ids) and len(set(f.ids))==len(ix)
  block={k:v[sl][idx] for k,v in a.items()};Z=zcol(block,norm)
  for t in [np.zeros(3),np.array([.002,-.003,.001])]:
   c=descr(f,t,norm)
   ref=physical_descriptors(dict(points_camera=c['x'],intrinsics=f.K,image_edges=f.tree.data,image_size=f.size))
   base=zcol(ref,norm)
   rec=dict(j=j,nonzero=bool(t.any()),raw={},models={})
   if not t.any():
    for k,js in [('XS',[0,1,7,8]),('XJ',[4,5,6,7,8,13]),('XV',[0,3,5,6,8])]:
     u=ref[k][:,js];v=block[k][:,js]
     rec['raw'][k]=[np.nanmax(abs(u-v),axis=0),np.sum(np.isfinite(u)!=np.isfinite(v),axis=0)]
   for sem in ['legacy','designed']:
    X=fromcache(base,sem);Y=c[sem]
    rec[sem]=np.max(abs(X-Y),axis=0)
    if not t.any():rec[sem+'_cache']=np.max(abs(fromcache(Z,sem)-Y),axis=0)
   for name,net in nets.items():
    for p in P:
     k=math.ceil(p*len(idx));pred=[infer(net,X[:,cols(name)],p) for X in (fromcache(base if t.any() else Z,'legacy'),c['legacy'],c['designed'])]
     sel=[order(f.ids,s)[:k] for s in pred];o=np.lexsort((f.ids,-pred[0]))[:k]
     rec['models'][name+str(p)]=dict(logit=max(abs(pred[0]-pred[1])),changed=len(set(sel[0])^set(sel[1])),physical=np.array_equal(np.sort(sel[0]),np.sort(sel[1])),ordered=np.array_equal(sel[0],sel[1]),tie=len(set(o)^set(sel[0])),mismatch=len(set(sel[2])^set(sel[1])),loss=[kernel(f,f.x[np.sort(q)],np.ones(k),t)[0] for q in sel])
   rows.append(rec)
 return rows
def replay(frames,a,nets,norm,teacher=None):
 state=np.zeros(3);tracker=PaperTracker();rows=[];balance=0.;stress=a['stress']
 for j,f0 in enumerate(frames):
  shift={'jump':3.*(j>=20),'drift':.1*j,'repeat':3.*(j>=14)-5.*(j>=28)}.get(stress,0.)
  obs=f0.x if shift==0 else R.from_rotvec(np.deg2rad([0,shift,0])).apply(f0.x)
  tree_origin=a.get('origin')=='tree_ready'
  if tree_origin:cache=cKDTree(f0.edge)
  tick=now();b=a['clock'];credit=a['state']!='fixed'
  if credit:
   balance=min(.05,balance+.023165933)
   budget=max(0,min(balance,{'flat':.023165933,'period':.05 if j%4==3 else .01422,'dynamic':.05 if not rows or rows[-1]['motion']>a['trigger'] or not rows[-1]['fresh'] else .01422}.get(a['state'],0)))
  else:budget=np.inf if b=='calls' else b/1000
  dispatched=now();start=tick;cpu0=time.process_time();end=start+budget;old=state.copy()
  f=NS(x=obs,K=f0.K,size=f0.size,tree=cache if tree_origin else cKDTree(f0.edge),ids=f0.ids)
  built=now()
  reserve=a.get('reserve_select',0) if a['model'] not in ('full','visible','original','random') else 0
  if built+reserve<end:
   sp=select(f,old,a,nets,norm,teacher[j] if teacher is not None else None)
   if stress=='weak' and 12<=j<20:
    ix,w,c,x,r=sp;sp=ix[::10],w[::10],c,x[::10],r
   prepared=now()
   win,r=solve(f,old,sp,a,end,tracker)
  else:
   prepared=built;r=dict(pub=None,calls=0,status='tree-limit',trials=[],theta=old.tolist());win=old
  pub=r.pop('pub');fresh=pub is not None and pub<end
  if fresh:state=win
  finished=now();cpu=time.process_time()-cpu0
  if credit:balance-=finished-start
  r.update(edge_clock=not tree_origin,acceptances=[q[5]+prepared-start for q in r['trials'] if q[6]],first_candidate=(r['trials'][0][5]+prepared-start if r['trials'] else None),reissued=bool(fresh and np.array_equal(old,state)),policy_time=dispatched-tick,deadline=('credit' if credit else 'strict' if b!='calls' else 'calls'),j=j,shift=shift,before=old,theta=state.copy(),fresh=fresh,motion=np.rad2deg(np.linalg.norm(state-old)),arrival=f0.time,tree=built-start,prepared=prepared-start,setup=prepared-built,publication=pub-start if fresh else None,returned=finished-start,cpu_total=cpu,budget=budget if np.isfinite(budget) else None,over=finished>end,debt=balance,tree_ready=finished-built)
  rows.append(r)
 return rows
def run(job,paths):
 import scipy
 avail=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{avail[0]})
 cpu=next(x.split(':')[-1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name'))
 t0=now();norm={k:np.array(x) for k,x in json.loads(paths['norm'].read_bytes()).items()}
 nets={} if 'trained' in job else oldnets(paths['checkpoint'])
 if 'trained' in job:
  from fit import decode
  for key,d in job['trained'].items():
   name,seed=key.split('_');nets[name,int(seed)]=decode(name,d,int(seed))
  if 'gate' in job:
   for key in ('geom','head','dense'):nets[key,20261127]=nets[job['gate'],20261127]
   aux=torch.nn.Linear(16,1);aux.load_state_dict({k:torch.tensor(v) for k,v in job['head'].items()});nets['aux']=aux.eval()
 tr=job['track'];cam=job['camera'];geo=json.loads(gzip.decompress(paths['geometry'].read_bytes()))['records']
 frames=[];truth=[];ts=[];qref=[];ww=[];scale=job['scales']
 for j,token in enumerate(tr['tokens']):
  s=geo[j]['states'][tr['camera']]
  meta=json.loads(gzip.decompress(paths['m'+str(j)].read_bytes())) if 'm'+str(j) in paths else dict(scene=tr['scene'],token=token,camera=tr['camera'],features=cam[j]['N'])
  if job['stage']=='inner':cam[j]['timestamp']=s['camera_timestamp']
  assert (meta['scene'],meta['token'],meta['camera'])==(tr['scene'],token,tr['camera']) and geo[j]['sample_token']==token and cam[j]['timestamp']==s['camera_timestamp']
  pose=np.array(s['perturbed_camera2lidar'])
  with np.load(paths['x'+str(j)],allow_pickle=False) as z:
   ids=z['feature_id'];N=len(ids);assert N==meta['features'] and z['conditions'].tolist()==[tr['condition']]
   f=NS(ids=ids,x=(z['xyz']-pose[:3,3])@pose[:3,:3],edge=z['image_edge_xy'],size=cam[j]['size'],K=np.array(cam[j]['intrinsics']),time=(s['camera_timestamp']-cam[0]['timestamp'])*1e-6)
   f.tree=cKDTree(f.edge);frames.append(f)
   truth.append(R.from_matrix(s['injected_Q']).inv().as_rotvec())
   if 'trained' in job:continue
   rad=np.repeat(np.deg2rad([.01,.1,.5]),13);a=z['delta'][[1,3,5],:26].reshape(39,2,N).transpose(2,0,1).astype(float)
   q=np.c_[(a[:,:,0]-a[:,:,1])/(2*rad)/np.repeat(scale['s_a'],13),a.sum(2)/rad**2/np.repeat(scale['s_c'],13)]
   w=z['weights'][6].astype(float);ts.append(order(ids,w*np.linalg.norm(q,axis=1)));qref.append(q);ww.append(w)
 assert len(frames)==40
 result=dict(cpu=cpu,affinity=avail[0],versions=[platform.python_version(),scipy.__version__,torch.__version__,np.__version__],setup=now()-t0,i=job['i'],stage=job['stage'],key=job['key'],cases=[],input=[idskey(f.ids) for f in frames],truth=truth)
 if job.get('audit'):result['audit']=audit(frames,nets,norm,paths['cache'])
 config=job['conditions'][:];np.random.default_rng(1213+job['i']).shuffle(config)
 import pickle,subprocess
 legal=[a for a in config if a['model']!='T2']
 if legal:
  fs=[NS(**{k:v for k,v in vars(f).items() if k!='tree'}) for f in frames]
  env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path)}
  answer=subprocess.run([sys.executable,str(Path(__file__).with_name('isolate.py'))],env=env,input=pickle.dumps((fs,legal,nets,norm),protocol=5),stdout=subprocess.PIPE,check=True)
  result['cases'].extend(pickle.loads(answer.stdout))
 for a in config:
  if a['model']!='T2':continue
  t=replay(frames,a,nets,norm,ts if a['model']=='T2' else None)
  result['cases'].append(dict(a=a,trace=t))
 if job['stage']=='switch':
  from switch_check import diagnose
  prior=json.loads(gzip.decompress(paths['trace'].read_bytes()))
  assert prior['input']==result['input'] and prior['i']==job['i']
  result['switch']=diagnose(frames,nets,norm,ts,prior,truth)
 if job['stage']=='B':
  from bench_joint import paired
  result['paired'],result['bank']=paired(frames,nets,norm,ts,ww,qref,truth)
 result['elapsed']=now()-t0
 return result
