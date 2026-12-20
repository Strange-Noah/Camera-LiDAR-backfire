"""Private Train-inner pilot. A separate execution domain from production Validation."""
import torch,numpy as np,cv2,json,gzip,os,time,copy,math,traceback
from time import perf_counter as now
from threadpoolctl import threadpool_limits
import clocks,worker11 as w,legal11 as l,gpu_ops as gpu,motion
from scipy.spatial.transform import Rotation as R
from scipy.spatial import cKDTree as Tree
def error(ex):return [type(ex).__name__,[(u.name,u.lineno) for u in traceback.extract_tb(ex.__traceback__)[-5:]]]
def restore_data(a,paths):
 tr=a['track'];assert tr['partition']=='train' and a['i']==72 and len(tr['tokens'])==40
 # Same shared sensor metadata, strictly filtered to the one authorized training trajectory.
 q=dict(tracks=[tr],intrinsics=[a['K']],allow=set(tr['tokens']),key='pilot')
 meta=motion.execute(q,paths|{'g0':paths['geometry']})
 data=[]
 for j,t in enumerate(tr['tokens']):
  b=meta['packets']['0'][j];assert b['token']==t
  data.append((paths[f'im{j}'].read_bytes(),paths[f'pc{j}'].read_bytes(),np.asarray(a['K'][j]),b['motion']))
 gt=w.loadrows(paths['geometry'])['records'][0]['states'][tr['camera']]['injected_Q']
 return data,R.from_matrix(gt).inv().as_rotvec(),meta['maximum']
def synced(fn,*args):
 torch.cuda.synchronize();t=now();x=fn(*args);torch.cuda.synchronize();return x,1000*(now()-t)
def run(a,paths,save,check):
 assert torch.cuda.is_available()
 os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});cv2.setNumThreads(1)
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cudnn.allow_tf32=False
 with threadpool_limits(limits=1),torch.no_grad():
  return compare(a,paths,save,check)
def compare(a,paths,save,check):
 t=now();torch.cuda.init();torch.cuda.synchronize()
 info=dict(gpu=torch.cuda.get_device_name(0),gpu_count=torch.cuda.device_count(),cpu=next(x.split(':')[-1].strip() for x in open('/proc/cpuinfo') if x.startswith('model name')),init=now()-t,torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,opencv=cv2.__version__,threads=torch.get_num_threads())
 data,truth,info['motion_max']=restore_data(a,paths)
 norm,nets=w.normnet(paths);gate=json.loads(paths['gate'].read_bytes())
 trained={k:w.model(w.loadrows(paths[k])['result']) for k in ['B','C']}
 gnets={k:gpu.Gate(v) for k,v in nets.items()};gtrained={k:(copy.deepcopy(v[0]).to(gpu.device),*v[1:]) for k,v in trained.items()}
 old=(clocks.extract_corners,l.maps,l.predict11)
 def select(level):
  clocks.extract_corners=gpu.corners if level>=1 else old[0]
  l.maps=gpu.maps if level>=2 else old[1]
  l.predict11=gpu.predict if level>=3 else old[2]
 def frame(d):
  f=clocks.front(d)[0];f.tree=Tree(f.xy);f.x=(f.pts-f.pose[:3,3])@f.pose[:3,:3]
  return f
 def close(u,v):return float(np.max(np.abs(u-v),initial=0))
 def pack(d,level):
  select(level);f=frame(d);z=np.zeros(3)
  support=l.current(f,z,(gnets if level>=3 else nets)['C2'],norm)
  plus=l.maps(f);X,_,ix,*_=l.sample(f,z,plus)
  pred=l.predict11((gtrained if level>=3 else trained)['C'],X)
  qs=[z,np.array([.001,0,0]),np.array([0,-.003,0])]
  costs=np.array([l.kernel(f,support[3],support[1],q)[0] for q in qs])
  return f,support,ix,pred,costs
 warm=(paths['warmim'].read_bytes(),paths['warmpc'].read_bytes(),*data[0][2:])
 errors=[];tests=[];good={0,1,2,3}
 for level in range(4):
  try:pack(warm,level)
  except Exception as exc:
   if not level:raise
   errors.append(['warm',level,error(exc)]);good.discard(level)
 rng=np.random.default_rng(310019)
 for j in [0,10,20,30]:
  check();d=data[j];points=np.frombuffer(d[1],dtype=np.float32).reshape(-1,5)
  for rep in range(3):
   res={};times={}
   for level in rng.permutation(sorted(good)):
    level=int(level)
    try:res[level],times[level]=synced(pack,d,level)
    except Exception as exc:
     if not level:raise
     errors.append(['micro',level,error(exc)]);good.discard(level)
   f,s,ix,y,c=res[0]
   for level,(b,r,sub,pred,costs) in res.items():
    item=dict(frame=j,level=level,rep=rep,ms=times[level],N=len(f.ids),V=len(ix),identity=np.array_equal(f.ids,b.ids) and np.array_equal(r[0],s[0]) and np.array_equal(ix,sub),edges=np.array_equal(f.xy,b.xy))
    if item['identity']:
     item.update(weight_error=close(s[1],r[1]),logit_error=close(y,pred),loss_error=close(c,costs),order=np.array_equal(np.argsort(c),np.argsort(costs)))
    tests.append(item)
   if rep==0:
    row=dict(frame=j,level=4,rep=rep)
    try:
     raw,host=synced(gpu.tensor,points);_,back=synced(raw.cpu)
     row.update(h2d_ms=host,d2h_ms=back)
     for k,fn,args in [('cpu_corners',old[0],[points]),('gpu_corners',gpu.corners,[points]),('cpu_map',old[1],[f]),('gpu_map',gpu.maps,[f])]:
      _,row[k]=synced(fn,*args)
     pts,ww=s[3],s[1]
     (value,n,_),row['cpu_loss']=synced(l.kernel,f,pts,ww,np.zeros(3))
     (uv,dd),row['gpu_query']=synced(gpu.objective,f,pts,ww,np.zeros(3))
     truth_uv,mask=l.project(pts,f.K,*f.size)
     val=-float(ww[mask]@np.exp(-dd*dd/162).sum(1))
     row.update(n=n,visible=len(uv),loss_error=abs(value-val),dist_error=close(f.tree.query(truth_uv[mask],k=10)[0],dd))
    except Exception as exc:errors.append(['g4',j,error(exc)])
    tests.append(row)
 save('micro',dict(info=info,rows=tests,errors=errors))
 # No algorithm changes. G1 retains CPU models, pixel edges and exact CPU KD-tree.
 # In fixed mode the front end still runs; only the wall-clock cut is disabled.
 result={};methods=a['methods'];budget=l.CFG['budget_s']
 for mode in ['fixed','timed']:
  l.CFG['budget_s']=budget if mode=='timed' else float('inf')
  for m in methods:
   check();runs={}
   for level in rng.permutation(sorted(good.intersection({0,1,3}))):
    level=int(level);select(level)
    try:
     nn=gnets if level==3 else nets
     learned=(gtrained if level==3 else trained).get(m[0]) if m in ('C-N','B1','B2') else None
     tr,elapsed=synced(l.rollout,data,np.zeros(3),m,nn,norm,gate,learned,True)
     assert len(tr)==40
     er=np.degrees((R.from_rotvec(truth).inv()*R.from_rotvec([x['theta'] for x in tr])).magnitude())
     compact=[{k:q.get(k) for k in ['kind','reason','calls','queries','theta','available','done','built','points','map_s','winner','selected','requests','reliable','cpu']} for q in tr]
     runs[str(level)]=dict(trace=compact,elapsed_ms=elapsed,final=float(er[-1]),errors_deg=er.tolist())
    except Exception as exc:errors.append([mode,m,level,error(exc)])
   record=dict(method=m,mode=mode,runs=runs,errors=list(errors),peak=torch.cuda.max_memory_allocated())
   save(mode+'_'+m,record)
   result[mode+'_'+m]=list(runs)
 select(0);l.CFG['budget_s']=budget
 return dict(info=info,coverage=result,errors=errors,peak=torch.cuda.max_memory_allocated())
