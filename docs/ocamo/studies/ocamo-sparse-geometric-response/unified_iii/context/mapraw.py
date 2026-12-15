from control import *
from prep import one
import math
keys=load('ctx/members');o=load('ctx/objs')
def targets(i):
 a,v=one(0) if i==-1 else job('III',i);t=a['track']
 geo=json.loads(gzip.decompress(getb(v['geometry'])))['records']
 out={}
 for j,tok in enumerate(t['tokens']):
  assert geo[j]['sample_token']==tok
  z=geo[j]['states'][t['camera']]
  if i!=-1:assert z['camera_timestamp']==a['camera'][j]['timestamp']
  for tag,ch,ts,ext in [('im',t['camera'],z['camera_timestamp'],'.jpg'),('pc','LIDAR_TOP',z['timestamp'],'.pcd.bin')]:
   out[tag+str(j)]=(ch,str(ts)+ext)
  if i==-1:break
 return out
wanted=dict(zip(range(-1,24),ThreadPoolExecutor(5).map(targets,range(-1,24))))
needle=set(tuple(z) for w in wanted.values() for z in w.values())
def shard(k):
 name=keys[k];key=o[name.split('/')[-1].split('.')[0]]
 lines=gzip.decompress(raw(name)).splitlines();pos=0;d={}
 first=raw(key,'bytes=0-1535');step=1536 if first[156:157]==b'x' else 512
 for l in lines:
  x=json.loads(l);s=x['path'].split('__');pos+=step
  if len(s)>=3 and (s[-2],s[-1]) in needle:
   d[(s[-2],s[-1])]=dict(key=key,bytes=x['size'],offset=pos,sha256=x['sha256'],format='tar')
  pos+=math.ceil(x['size']/512)*512
 if d:getb(next(iter(d.values())))
 return d
d={}
for part in ThreadPoolExecutor(6).map(shard,range(608,654)):d.update(part)
out={str(i):{a:d[tuple(t)] for a,t in v.items() if tuple(t) in d} for i,v in wanted.items()}
print(len(needle),len(d),[len(v) for v in out.values()]);dump('ctx/raw.json',out)
print('missing',list(needle-set(d))[:4])
