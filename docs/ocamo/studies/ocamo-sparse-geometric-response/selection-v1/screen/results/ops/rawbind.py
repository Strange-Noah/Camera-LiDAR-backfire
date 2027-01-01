from bind import *
import tarfile
from concurrent.futures import ThreadPoolExecutor
def rows(fp):
 d=json.JSONDecoder();buf=''
 while True:
  chunk=fp.read(2**20);buf+=chunk;i=0
  while i<len(buf):
   while i<len(buf) and buf[i] in ' \n\t\r,[]':i+=1
   if i==len(buf):break
   try:x,i=d.raw_decode(buf,i)
   except json.JSONDecodeError:break
   yield x
  buf=buf[i:]
  if not chunk:assert not buf;return
  assert len(buf)<1048576
def rigid(r):
 w,x,y,z=r['rotation'];assert abs(w*w+x*x+y*y+z*z-1)<2e-5
 return [a+[b] for a,b in zip([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]],r['translation'])]+[[0,0,0,1]]
def mul(a,b):return [[sum(x*y for x,y in zip(row,col))for col in zip(*b)]for row in a]
def diff(a,b):return max(abs(x-y)for u,v in zip(a,b)for x,y in zip(u,v))
def build():
 idx,h=index();reg=get_reg(s);wanted={};seen={};tracks={};refs={}
 def check(i):
  a,rs=reg['inputs'][str(i)];t=a['track']
  g=json.loads(gzip.decompress(sub(rs['geometry'])))['records'];assert len(g)==len(a['K'])==40
  assert all(o['sample_token']==token and t['camera'] in o['states'] for o,token in zip(g,t['tokens']))
  tracks[str(i)]=a
  refs[str(i)]={k:v for k,v in rs.items() if re.fullmatch('geometry|im[0-9]+|x[0-9]+',k)}
  assert len(refs[str(i)])==81
  if i in CLOCK_TRACKS:
   for j,token in enumerate(t['tokens']):
    state=g[j]['states'][t['camera']];seen[i,j]=state
    for ch,k in [('LIDAR_TOP','timestamp'),(t['camera'],'camera_timestamp')]:wanted[token,ch]=state[k]
 with ThreadPoolExecutor(4) as pool:list(pool.map(check,TRACKS))
 scenes=reg['scenes']['inner']
 assert len(set(scenes.values()))==2
 (HERE/'tracks.json').write_bytes(enc(dict(registration=REG,tracks=tracks,scenes=scenes,refs=refs)))
 print('tracks',len(tracks),collections.Counter(scenes.values()),len(wanted),flush=True)
 obj=idx[602]['object'];sample={};names={'sample_data','calibrated_sensor','ego_pose'}
 # Metadata only, in memory. Retain only requested identities.
 buf=sub(obj)
 def tables():
  with tarfile.open(fileobj=io.BytesIO(buf),mode='r:gz')as tar:
   for item in tar:
    t=Path(item.name).stem
    if t in names and 'v1.0-trainval/'in item.name:yield t,tar.extractfile(item)
 tokens={k[0] for k in wanted}
 for k,f in tables():
  if k!='sample_data':continue
  for x in rows(io.TextIOWrapper(f)):
   if x['is_key_frame'] and x['sample_token'] in tokens:
    pair=x['sample_token'],x['filename'].split('/')[-2]
    if pair in wanted:
     assert pair not in sample and wanted[pair]==x['timestamp']
     sample[pair]=x
  break
 assert set(wanted)==set(sample)
 tables2={}
 for k,f in tables():
  if k=='sample_data':continue
  ids={x[k+'_token']for x in sample.values()}
  tables2[k]={x['token']:x for x in rows(io.TextIOWrapper(f)) if x['token'] in ids}
  assert ids==set(tables2[k])
 del buf
 files={Path(x['filename']).name for (tok,ch),x in sample.items() if ch=='LIDAR_TOP'}
 def lidar(i):
  z=idx[i];off=0;res={}
  for line in gzip.decompress(sub(z['members'])).splitlines():
   r=json.loads(line);n=int(r['size']);p=r['path']
   if '/samples/LIDAR_TOP/' in p and Path(p).name in files:
    res[Path(p).name]=dict(key=z['object']['key'],offset=off+1536,bytes=n,sha256=r['sha256'])
   off+=1536+512*((n+511)//512)
  assert 1024<=z['object']['bytes']-off<=11264
  return res
 parts=list(range(645,653))
 with ThreadPoolExecutor(4) as pool:loc={k:v for part in pool.map(lidar,parts)for k,v in part.items()}
 print('matched',len(loc),len(files),[sum(Path(sample[t,'LIDAR_TOP']['filename']).name in loc for t in tracks[str(i)]['track']['tokens'])for i in CLOCK_TRACKS],flush=True)
 Path('matched.json').write_bytes(enc(dict(matches=loc,files=sorted(files))))
 if Path('extra.json').exists():
  for e in json.loads(Path('extra.json').read_bytes()):
   assert e['name'] in files
   if e['name'] in loc:assert e['ref']['sha256']==loc[e['name']]['sha256']
   loc[e['name']]=e['ref']
 def compact(z):return {k:z[k]for k in ('rotation','translation')}
 def pose(x):
  a=tables2['ego_pose'][x['ego_pose_token']];assert a['timestamp']==x['timestamp'];return compact(a)
 raw={};err=[]
 for i in CLOCK_TRACKS:
  raw[str(i)]=[];a=tracks[str(i)]
  for j,token in enumerate(a['track']['tokens']):
   l,c=[sample[token,ch]for ch in ('LIDAR_TOP',a['track']['camera'])]
   L,C=[tables2['calibrated_sensor'][x['calibrated_sensor_token']]for x in (l,c)]
   assert diff(C['camera_intrinsic'],a['K'][j])<=1e-8
   o=seen[i,j];initial=rigid(C);Q=[row+[0.] for row in o['injected_Q']]+[[0.,0.,0.,1.]]
   packet=[compact(L),pose(l),pose(c),mul(initial,Q)]
   err.append(diff(mul(mul(rigid(pose(l)),rigid(L)),o['perturbed_camera2lidar']),mul(rigid(pose(c)),packet[-1])))
   raw[str(i)].append(dict(token=token,time=c['timestamp'],lidar=l['timestamp'],motion=packet,ref=loc.get(Path(l['filename']).name),name=Path(l['filename']).name))
 assert max(err)<1e-7,max(err)
 Path('packets.json').write_bytes(enc(raw))
 raw={i:[{k:v for k,v in r.items() if k!='name'}for r in rows]for i,rows in raw.items() if all(r['ref']for r in rows)}
 Path('raw.json').write_bytes(enc(raw))
 Path('raw-source.json').write_bytes(enc(dict(index=h,metadata=obj,geometry_residual=err,members=[idx[i]['members']for i in parts],extra=json.loads(Path('extra.json').read_bytes())if Path('extra.json').exists()else [],motion=MOTION,raw=meta(enc(raw)))))
 print('raw',len(err),len(loc),max(err),sha(enc(raw)))
if __name__=='__main__':build()
