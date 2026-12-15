"""Join only the allowlisted observation identities from the shared dataset metadata.
No scene labels, annotations, GT angle or off-split sensor payloads are exported."""
from features import *
from original import rigid
def rows(path):
 decoder=json.JSONDecoder()
 with path.open() as fp:
  buf=''
  while True:
   chunk=fp.read(2**20);buf+=chunk;i=0
   while i<len(buf):
    while i<len(buf) and buf[i] in ' \n\t\r,[]':i+=1
    if i==len(buf):break
    try:x,i=decoder.raw_decode(buf,i)
    except json.JSONDecodeError:break
    yield x
   buf=buf[i:]
   if not chunk:assert not buf;return
   assert len(buf)<1024*1024
def transform(obs):
 l,el,ec,c=obs
 return np.linalg.inv(rigid(l))@np.linalg.inv(rigid(el))@rigid(ec)@np.asarray(c)
def execute(a,paths):
 start=now();wanted={};observed={};out={}
 for i,t in enumerate(a['tracks']):
  assert t['partition']=='validation'
  rec=json.loads(gzip.decompress(paths['g'+str(i)].read_bytes()))['records']
  for j,token in enumerate(t['tokens']):
   assert rec[j]['sample_token']==token
   s=rec[j]['states'][t['camera']]
   for ch,ts in [('LIDAR_TOP','timestamp'),(t['camera'],'camera_timestamp')]:wanted[token,ch]=s[ts]
   observed[i,j]=s
 meta={}
 for x in rows(paths['sample_data']):
  if x['sample_token'] in a['allow'] and x['is_key_frame']:
   k=x['sample_token'],x['filename'].split('/')[-2]
   if k in wanted:
    assert x['timestamp']==wanted[k] and k not in meta
    meta[k]=x
 assert set(meta)==set(wanted)
 def select(table):
  ids={v[table+'_token'] for v in meta.values()}
  return {x['token']:x for x in rows(paths[table]) if x['token'] in ids}
 cal=select('calibrated_sensor');ego=select('ego_pose')
 def compact(row):return {k:row[k] for k in ['translation','rotation']}
 errors=[]
 for i,t in enumerate(a['tracks']):
  out[str(i)]=[]
  for j,token in enumerate(t['tokens']):
   l,c=[meta[token,ch] for ch in ['LIDAR_TOP',t['camera']]]
   def e(row):return compact(ego[row['ego_pose_token']])
   s=observed[i,j];cam=cal[c['calibrated_sensor_token']]
   assert np.allclose(cam['camera_intrinsic'],a['intrinsics'][i][j],rtol=0,atol=1e-8)
   initial=rigid(cam);initial[:3,:3]=initial[:3,:3]@np.array(s['injected_Q'])
   packet=[compact(cal[l['calibrated_sensor_token']]),e(l),e(c),initial.tolist()]
   err=float(np.max(abs(transform(packet)-np.array(s['perturbed_camera2lidar']))))
   errors.append(err)
   out[str(i)].append(dict(motion=packet,time=c['timestamp'],lidar=l['timestamp'],token=token))
 assert max(errors)<1e-5
 return dict(i=0,key=a['key'],cases=[],maximum=max(errors),errors=errors,count=len(meta),packets=out,elapsed=now()-start)
