"""Private CPU worker. No truth or teachers in rollout(). All times in seconds."""
from contextnet import *
from original import extract_corners,camera_edges,quality_features,loss
from preselection import scores
from motion import transform
import cv2,scipy
from threadpoolctl import threadpool_limits
hardware=None
observations={}
def front(raw,deadline=np.inf):
 im,lid,K,packet=raw
 image=cv2.imdecode(np.frombuffer(im,np.uint8),cv2.IMREAD_COLOR)
 xyz=np.frombuffer(lid,dtype=np.float32).reshape(-1,5)
 assert image.shape[:2]==(900,1600)
 pose=transform(packet);decode=now()
 if decode>=deadline:return None,decode,decode
 pts,ids,_=extract_corners(xyz);points=now()
 if points>=deadline:return None,decode,points
 edges,mask=camera_edges(image);y,x=np.where(mask);xy=np.column_stack((x,y))
 assert len(pts)>0 and len(x)>=10
 return NS(pts=pts,ids=ids,K=K,pose=pose,edges=edges,xy=xy,size=[1600,900]),decode,points
def native(f,tracker,model):
 x=quality_features(f.pts,f.pose,f.K,f.edges);score=float(scores(model,x[None])[0])
 accepted=score>=model['threshold'];trials=[];start=now()
 def objective(t):
  v=loss(f.tree,f.pts,f.pose,f.K,f.edges.shape,t)
  trials.append((t,v));return v
 update=tracker.update(objective) if accepted else {'status':'REJECTED'}
 return score,accepted,trials,update['status'],start
def rollout(config,raw,ts,norm,net,gate,budget):
 orig=config['model']=='O';theta=np.zeros(3);tracker=PaperTracker();ref=PaperTracker()
 state=torch.zeros(16),None;rows=[]
 for j,obs in enumerate(raw):
  before=theta.copy();newstate=state;published=None;trials=[];accepted=False;score=None;log={};status='DEADLINE';parity=True;compare=None
  cpu=time.process_time();t0=now();end=t0+budget
  f,dec,points=front(obs,end);features=now();ready=None;start=None;candidate=None
  if f is not None and features+config["guard"]<end:
   f.tree=KDTree(f.xy);ready=now()
   if orig:
    score,accepted,trials,status,start=native(f,tracker,gate)
    done=now()
    if status=='UPDATED':
     theta=tracker.theta.copy();published=now()
   elif ready+config['reserve_select']<end:
    f.x=(f.pts-f.pose[:3,3])@f.pose[:3,:3]
    sup,newstate=support(f,before,norm,net,config['p'],state,config['lag'])
    start=now()
    result,log=solve(f,before,sup,config,end)
    if log['pub'] is not None:
     # solve committed an immutable best-so-far at each logged acceptance.
     theta=result;published=log['pub']
    if start<end:state=newstate
  returned=now();cpu_elapsed=time.process_time()-cpu
  if orig:
   if accepted:
    assert len(trials)==7
    # Out-of-clock verification of the full-support wrapper, never timed as production.
    if config['repeat']==0:
     f.x=(f.pts-f.pose[:3,3])@f.pose[:3,:3]
     reference=ref.update(lambda q:kernel(f,f.x,np.ones(len(f.x)),q)[0])
     compare=float(np.max(abs(ref.theta-tracker.theta)))
     parity=reference['status']==status and compare<=1e-7
    candidate=done-t0
   log.update(status=status,calls=len(trials),physical=len(trials),accepted=accepted,gate=score,parity=parity,pose_delta=compare,trials=[[q.tolist(),v] for q,v in trials],solver=done-start,accepted_count=tracker.accepted)
  else:
   log.setdefault('trials',[]);log.setdefault('calls',0);log.setdefault('status',status)
   candidate=log['trials'][0][5]+start-t0 if log['trials'] else None
   log['physical']=log['calls']-log.get('cache',0)
   vals=[r[2] for r in log['trials']]
   log['zero_loss']=bool(vals and not any(vals))
   log['flat']=bool(len(vals)>1 and np.ptp(vals)<1e-12)
   log['seen_query']=bool(log.get('queries',0))
  fresh=published is not None
  if fresh:assert published<=end
  log.update(t0=t0,t_done=returned,j=j,before=before,theta=theta.copy(),arrival=ts[j],next_arrival=ts[j+1] if j+1<len(ts) else None,shift=0.,fresh=fresh,publication=published-t0 if fresh else None,first_candidate=candidate,first_publish=((next((z[5] for z in log['trials'] if z[-1]),0)+start-t0) if fresh and not orig else published-t0 if fresh else None),motion=np.rad2deg((R.from_rotvec(before).inv()*R.from_rotvec(theta)).magnitude()),returned=returned-t0,cpu_total=cpu_elapsed,over=returned>end,budget=budget if np.isfinite(budget) else None,decoded=dec-t0,points=points-t0,features=features-t0 if f else None,built=ready-t0 if ready else None,tree_ready=returned-ready if ready else 0,from_features=returned-features if ready else None,solve_at=start-t0 if start else None)
  rows.append(log)
 return rows
def execute(a,paths):
 global hardware
 t0=now();import platform
 cp=min(os.sched_getaffinity(0));os.sched_setaffinity(0,{cp});cv2.setNumThreads(1)
 cpu=next(x.split(':')[-1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name'))
 if hardware is None:hardware=(cpu,cp)
 assert hardware==(cpu,cp)
 norm={k:np.asarray(v) for k,v in json.loads(paths['norm'].read_bytes()).items()}
 model=json.loads(paths['gate'].read_bytes())
 nets={k:decode(v) for k,v in a['models'].items()}
 packets=a['packets'];ts=[(p['time']-packets[0]['time'])*1e-6 for p in packets]
 raw=[(paths['im'+str(j)].read_bytes(),paths['pc'+str(j)].read_bytes(),np.asarray(a['camera'][j]['intrinsics']),p['motion']) for j,p in enumerate(packets)]
 init=now()
 warm=(paths['warmim'].read_bytes(),paths['warmpc'].read_bytes(),raw[0][2],packets[0]['motion'])
 with threadpool_limits(limits=1):
  f=front(warm)[0];f.tree=KDTree(f.xy);native(f,PaperTracker(),model)
  f.x=(f.pts-f.pose[:3,3])@f.pose[:3,:3]
  for m in nets.values():support(f,np.zeros(3),norm,m,.025,(torch.zeros(16),None),False)
  warmtime=now()-init
  out=dict(i=a['i'],key=a['key'],stage=a['stage'],cpu=cpu,affinity=cp,versions=[np.__version__,torch.__version__,scipy.__version__,cv2.__version__],init=init-t0,warmup=warmtime,input=[p['token'] for p in packets],cases=[])
  configs=a['conditions'][:];np.random.default_rng(1213+a['i']).shuffle(configs)
  for config in configs:
   clock=config['clock'];budget=np.inf
   if clock=='B_O':
    assert len(observations)==24
    times=[[row[rep] for row in observations.values()] for rep in range(3)]
    pooled=[np.percentile(np.concatenate(t),95) for t in times]
    budget=float(np.median(pooled));out['native_p95']=pooled
   elif isinstance(clock,(float,int)):budget=clock*.001
   trace=rollout(config,raw,ts,norm,nets.get(config['model']),model,budget)
   out['cases'].append(dict(a=config,trace=trace))
   if config['model']=='O':
    observations.setdefault(a['i'],{})[config['repeat']]=[z['returned'] for z in trace if z['calls']==7]
  if a['stage']=='native':out['native_parity']=all(z['parity'] for c in out['cases'] for z in c['trace'])
 # Offline identity and scoring only after independent rollouts.

 assert out['input']==a['track']['tokens']

 out['elapsed']=now()-t0
 return out
