"""Controller replay verification. Uses existing results and geometry metadata. Never runs an arm."""
from cloud import *
import gzip,io,statistics as st
from concurrent.futures import ThreadPoolExecutor
sys.path[:0]=[str(HERE/'src/screen'),str(HERE/'src')]
import plan,readback,check_design
from scipy.spatial.transform import Rotation as R
import numpy as np
class Bytes:
 def __init__(self,b):self.b=b
 def read_bytes(self):return self.b
def near(a,b):
 assert abs(a-b)<1e-7,(a,b)
def dist(u,v):return np.degrees((u.inv()*v).magnitude())
def group(task):return 'clock' if task['kind']=='clock'else 'original' if task['event']=='original'else task['event'][:-2]
def bank(t,s):
 a=t*R.from_rotvec(np.vstack(check_design.generate(s)),degrees=True)
 return a[np.all(np.abs(a.as_rotvec(degrees=True))<=18,axis=1)]
def geometry(rec):
 v=rec['refs']
 def one(i):
  a=rec['tracks'][i]['track'];r=v[i]['geometry'];start=r.get('offset')
  if start is not None:
   o=s.get_object(Bucket=B,Key=r['key'],Range='bytes=%d-%d'%(start,start+r['bytes']-1));b=o['Body'].read()
   assert o['ResponseMetadata']['HTTPStatusCode']==206
  else:b=get(r['key'],r['sha256'])
  assert sha(b)==r['sha256'] and len(b)==r['bytes']
  z=json.loads(gzip.decompress(b))['records']
  assert [d['sample_token']for d in z]==a['tokens']
  l=[d['states'][a['camera']]for d in z]
  times=[(d['camera_timestamp']-l[0]['camera_timestamp'])/1e6 for d in l]
  g=R.from_matrix(np.array([d['injected_Q']for d in l])).inv()
  assert max(dist(g[0],g))<1e-7
  return int(i),(g[0],times)
 with ThreadPoolExecutor(4)as pool:return dict(pool.map(one,v))
def verify(x,rec,raw,geo):
 task=x['task'];i=task['track'];key=str(i);ev=task['event'];cl=group(task)=='clock'
 assert x['scene']==rec['scenes'][key]and x['engine']==plan.ENGINE
 hashes={k:v['sha256']for k,v in rec['refs'][key].items()}
 if cl:hashes.update({'pc'+str(j):q['ref']['sha256'] for j,q in enumerate(raw[key])})
 assert sha(enc(hashes))==x['input_sha']
 G,ts=geo[i];near(dist(G,R.from_rotvec(x['reference'])),0)
 assert np.max(abs(np.array(ts)-x['timestamps']))<1e-9
 t=R.identity()
 if ev!='original':
  v=np.zeros(3);v['xyz'.index(ev[-1])]=float(ev[:-2])*(1 if ev[-2]=='+' else -1)
  t=G*R.from_rotvec(v,degrees=True)
 init=dist(t,G);tol=1+1e-8
 dt=st.median(np.diff(ts));H=ts[-1]+dt
 checks=dict(frames=0,causal=0,ranking=0,oracle=0,timing=0,events=0,missing_support=0)
 for arm,block in x['loops'].items():
  q=t;cursor=0;fresh=[];hist=[];moves=harm=0
  m=block['metrics'];near(m['initial'],init);near(m['H'],H)
  for j,r in enumerate(block['trace']):
   b=max(ts[j],cursor);cursor=b+r['done']
   near(r['arrival'],ts[j]);near(r['queue'],b-ts[j])
   assert r['history']<=sum(hist[-(4 if arm in ['mean','rank','medoid','median']else 5):])
   if r['history']:assert arm in ('past','past_direct','mean','rank','medoid','median')
   v=R.from_rotvec(r['pose']);e=dist(G,v);e0=dist(G,q)
   near(r['before_error'],e0);near(r['error'],e)
   assert (dist(q,v)>1e-8)==(r['kind']=='MOVE')
   valid=r['kind']!='NO_RESULT';hist.append(valid)
   if valid:
    when=b+r['available']if cl else ts[j]
    near(r['delivery'],when)
    if when<H:
     fresh.append((when,e))
     if r['kind']=='MOVE':moves+=1;harm+=int(e-e0>.05)
   else:assert r['delivery']is None and r['available']is None
   q=v;checks['frames']+=1;checks['causal']+=1;checks['timing']+=int(cl)
  assert (moves,harm,len(fresh))==(m['moves'],m['harm'],m['fresh'])
  tt=[0]+[a[0]for a in fresh]+[H];ee=[init]+[a[1]for a in fresh]
  near(m['A'],sum((b-a)*e for a,b,e in zip(tt,tt[1:],ee))/H)
  near(m['E'],ee[-1]);near(m['p95'],np.percentile([r['done']for r in block['trace']],95))
  if init>tol:
   good=len(fresh)
   while good and fresh[good-1][1]<=tol:good-=1
   stable=len(fresh)-good>=6 and H-fresh[good][0]+1e-10>=5*dt
   assert stable==m['stable'];near(m['cap'],fresh[good][0]if stable else H)
  else:
   ok=max(ee)<=tol
   assert m['preserved']==ok and m['active']==(ok and len(fresh)>=5)
  checks['events']+=1
 if cl:return checks
 a=x['static'];near(a['start_error'],init)
 hb=bank(t,0);err=dist(G,hb);near(a['nearest'],min(err));assert len(hb)==a['H']and len(bank(t,.5))==a['D']
 def winner(r):
  if r is None or r.get('winner')is None:checks['missing_support']+=1;return
  near(r['error'],err[r['winner']]);near(r['excess'],r['error']-min(err));checks['ranking']+=1
 for r in a['records']:
  if r['status']!='ok':continue
  for v in r['methods'].values():winner(v)
  for v in r.get('paired',{}).get('merged',{}).values():winner(v)
  for row in r.get('paired',{}).get('rows',{}).values():
   for k in ('equal','selected'):
    if k in row:winner(row[k])
  for z in r.get('study',[]):
   for k,v in z.get('variants',{}).items():
    if not v['accepted']:continue
    assert v['r_prim']<=2e-7 and v['violation']<=2e-7
    near(v['floor'],z['gamma_lp']-2e-6 if k=='strict'else max(0,.9*z['gamma_lp']-2e-6))
    if v['selected_h']is not None:
     near(v['selected_error_deg'],err[v['selected_h']]);near(v['excess'],v['selected_error_deg']-min(err))
    for y in v.get('cross',{}).values():
     for tag in ('equal','wG','wZ'):winner(y[tag])
    checks['oracle']+=1
 return checks
def read_inputs():
 spec=json.loads(get(P+'spec.json'));ctrl=json.loads(get(P+'lease.json'))
 assert ctrl['freeze']==sha(enc(spec))and spec['revision']==REV and spec['registration']==plan.REG
 def binding(k):return json.loads(get(P+'binding/'+k,spec['inputs'][k]['sha256']))
 rec=binding('tracks.json');raw=binding('raw.json')
 return rec,raw,geometry(rec)
def load_tasks(iv):
 cal=json.loads(get(P+'settings.json'))['cal_sha']
 def one(t):
  k=t['id'];path='tasks/'+k+'.json.gz'
  if path not in iv:return None
  data=get(P+path);x,h=readback.read(Bytes(data),t,cal)
  q='verified/'+k+'.json.gz.json'
  if q in iv:
   a=json.loads(get(P+q));assert a['sha256']==h and a['input']==x['input_sha']and a['bytes']==len(data)
  return x
 with ThreadPoolExecutor(4)as pool:return [x for x in pool.map(one,plan.tasks())if x]
if __name__=='__main__':
 xs=load_tasks(inventory());checks=read_inputs()
 for x in xs:print(x['task']['id'],verify(x,*checks))
