"""Task-level entry. Only rollout in legal11 receives the online stream."""
from judge11 import *
import resource,platform,collections
from plan11 import A,B,C,TIMED,SEEDS,EV
from importlib.metadata import version
def normnet(paths):
 norm={k:np.asarray(v) for k,v in json.loads(paths['norm'].read_bytes()).items()}
 fit=loadrows(paths['fit'])
 nets={k:decode(fit['models'][k]) for k in ('C0','C2')}
 assert nets['C0'].base==0 and nets['C2'].base==2 and not any(m.history for m in nets.values())
 return norm,nets
def source(a,paths):
 geo=loadrows(paths['geometry'])['records'];tr=a['track'];cam=tr['camera'];frames=[];ts=[];uids=[];rot=[];raw=[]
 for j,tok in enumerate(tr['tokens'][:a.get('count',40)]):
  assert geo[j]['sample_token']==tok
  g=geo[j]['states'][cam];ts.append(g['camera_timestamp'])
  pose=np.array(g['perturbed_camera2lidar']);rot.append(R.from_matrix(g['injected_Q']).inv().as_rotvec())
  im=paths['im'+str(j)].read_bytes();key=str(j)
  if tr['partition']=='validation':
   z=a['packets'][j];K=np.array(a['camera'][j]['intrinsics'])
   assert z['token']==tok and z['time']==ts[-1] and z['lidar']==g['timestamp']
   assert np.allclose(transform(z['motion']),pose,atol=1e-7,rtol=0)
   lid=paths['pc'+key].read_bytes();raw.append((im,lid,K,z['motion']));uids.append([hashlib.sha256(im).hexdigest(),hashlib.sha256(lid).hexdigest()])
  else:
   K=np.array(a['K'][j])
   with np.load(paths['x'+key],allow_pickle=False) as z:
    assert z['conditions'].tolist()==[tr['condition']]
    edge=z['image_edge_xy'];p=z['xyz'];ids=z['feature_id']
   img=cv2.imdecode(np.frombuffer(im,np.uint8),cv2.IMREAD_COLOR)
   mask=camera_edges(img)[1];y,x=np.where(mask);xy=np.column_stack((x,y))
   assert np.array_equal(xy,edge[np.lexsort((edge[:,0],edge[:,1]))]) and len(np.unique(ids))==len(p)
   frames.append(NS(x=(p-pose[:3,3])@pose[:3,:3],ids=ids,K=K,size=[1600,900],xy=xy,tree=KDTree(xy),image=img))
   uids.append([hashlib.sha256(im).hexdigest(),idskey(p)])
 assert np.allclose(rot,rot[0],rtol=0,atol=1e-9) and min(np.diff(ts))>0
 return frames,raw,rot[0],(np.array(ts)-ts[0])*1e-6,uids
def negative(a,paths,frames,star,nets,norm):
 results=[]
 for event in loadrows(paths['positive'])['events']:
  name=event['method']
  if not name.startswith('B1'):continue
  seed=int(name.split('.')[1]);net=model(loadrows(paths['B'+str(seed)])['result'])
  for j,row in enumerate(event['trace']):
   f=frames[j];other=frames[(j+10)%40];t=np.array(row['before']);Q=np.asarray(row.get('Q',[]))
   rec=dict(method=name,e=event['e'],j=j,n=len(Q),same=np.array_equal(f.xy,other.xy))
   if len(Q):
    X=np.asarray(row['X']);X[:,4:]=net[1][4:]
    q=NS(**(vars(f)|dict(tree=other.tree,xy=other.xy)))
    Y=labels(t,Q,star)
    for label,x in [('original',row['X']),('actions',X),('shift',None)]:
     if x is None:
      if rec['same']:continue
      sup=current(q,t,nets['C2'],norm)
      if not len(sup[0]):continue
      u=loss_details(q,sup[3],sup[1],t)
      x=[]
      for pose in Q:
       z=loss_details(q,sup[3],sup[1],pose)
       x.append(features42(t,pose,u[0],z[0],u[2],z[2],len(q.ids),sup[1],q.size))
     pred=predict11(net,np.asarray(x));idx,chosen=choose(t,Q,pred,False)
     rec[label]=dict(index=idx,gain=error(t,star)-error(chosen,star),accuracy=np.mean((pred[:,0]>=0)==Y[:,0]),action_ok=(Y[idx,0]==1 if idx is not None else not Y[:,0].any()))
   results.append(rec)
 assert len(results)==5*14*40
 return dict(rows=results)
def perform(a,paths):
 tag=a['stage'];i=a['i']
 if tag in ('trainB','trainC','adapt'):return dict(result=fit('C' if tag=='trainC' else 'B',a['seed'],paths,tag=='adapt'),seed=a['seed'])
 if tag=='summary':
  from statistics11 import aggregate
  return aggregate(a,paths)
 frames,raw,star,times,uids=source(a,paths);norm,nets=normnet(paths)
 data=dict(track=i,sequence=hashid(a['track']['tokens']),images=uids,reference=star,times=times)
 if tag=='check':
  parity=controls(frames,nets,norm,star)
  rows,elapsed=generate(i,frames,star,norm,nets)
  return data|dict(parity=parity,generation=elapsed,points=sum(q['nC'] for q in rows),states=len(rows))
 if tag=='identity':
  return data|dict(initial=[start_pose(star,e) for e in range(14)] if i>=72 or a['track']['partition']=='validation' else [np.zeros(3)])
 if tag=='base':
  rows,t=generate(i,frames,star,norm,nets)
  return data|dict(rows=rows,generation=t)
 if tag=='negative':return data|negative(a,paths,frames,star,nets,norm)
 full=tag in ('original','controlled')
 if full:
  gate=json.loads(paths['gate'].read_bytes())
  warm=(paths['warmim'].read_bytes(),paths['warmpc'].read_bytes(),*raw[0][2:])
  z=front(warm)[0];z.tree=KDTree(z.xy);z.x=(z.pts-z.pose[:3,3])@z.pose[:3,:3]
  native(z,PaperTracker(),gate);maps(z)
  for m in nets.values():current(z,np.zeros(3),m,norm)
 else:gate=None
 models={}
 for key in paths:
  if key[0] in ('B','C') and key[1:].isdigit():
   rec=loadrows(paths[key])['result'];assert key==rec['family']+str(rec['seed'])
   models[key]=model(rec)
 if full:
  for k,m in models.items():predict11(m,np.zeros((3,42 if k[0]=='B' else 57)))
 events=[]
 for e in ([a['e']] if full else [0] if tag=='mine' else range(14)):
  start=start_pose(star,e);rep=a.get('repeat',0)
  if full:
   seq=list(TIMED);np.random.default_rng(np.random.SeedSequence([310019,i,e,rep])).shuffle(seq)
  else:seq={'A':A,'B':B,'C':C,'mine':['B1.'+str(a.get('seed'))]}[tag]
  if (full and rep==0) or tag=='A':events.append(dict(e=e,method='Hold',repeat=0,trace=[],score=judge([],start,star,times,full)))
  for m in seq:
   trained=models[m[0]+m.split('.')[1]] if '.' in m else None
   rows=rollout(raw if full else frames,start,m,nets,norm,gate,trained,full,tag in ('mine','B') and m.startswith('B1'))
   score=judge(rows,start,star,times,full)
   events.append(dict(e=e,repeat=rep,method=m,trace=rows,score=score))
   if tag=='mine':data.update(pool=mine(rows,score,star),seed=a['seed'])
 return data|dict(events=events)
def execute(a,paths):
 t=now();cp=min(os.sched_getaffinity(0));os.sched_setaffinity(0,{cp});cv2.setNumThreads(1)
 cpu=next(x.split(':')[-1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name'))
 with threadpool_limits(limits=1):
  z=perform(a,paths)
  assert torch.get_num_threads()==1 and os.sched_getaffinity(0)=={cp}
  return z|dict(key=a['key'],stage=a['stage'],part=a['index'],elapsed=now()-t,cpu=cpu,affinity=cp,
   rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,versions=[platform.python_version(),np.__version__,scipy.__version__,cv2.__version__,torch.__version__,version('Py-BOBYQA')])

