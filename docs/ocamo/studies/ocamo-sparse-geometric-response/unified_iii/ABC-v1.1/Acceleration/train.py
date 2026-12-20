"""Train-inner 72 only. Resolve network tar member byte ranges by timestamp."""
from runtime11 import *
import math,gzip
D=Path('abc11');reg=get(load(D/'registration'))
a,v=reg['inputs']['72'];assert a['track']['partition']=='train'
g=v['geometry'];b=raw(g['key'],rg(g).get('Range'));assert len(b)==g['bytes'] and sha(b)==g['sha256']
geo=json.loads(gzip.decompress(b))['records'];print(list(geo[0]['states'][a['track']['camera']]),flush=True)
need={}
for j,t in enumerate(a['track']['tokens']):
 assert geo[j]['sample_token']==t
 s=geo[j]['states'][a['track']['camera']]
 need['LIDAR_TOP',str(s['timestamp'])+'.pcd.bin']='pc'+str(j)
assert len(need)==40
keys=load('ctx/members');o=load('ctx/objs')
def shard(k):
 name=keys[k];key=o[name.split('/')[-1].split('.')[0]]
 b=raw(name);assert sha(b)==reg['indexes'][name]
 first=raw(key,'bytes=0-511');step=1536 if first[156:157]==b'x' else 512
 pos=0;d={}
 for line in gzip.decompress(b).splitlines():
  x=json.loads(line);s=x['path'].split('__');pos+=step
  if len(s)>=3 and (s[-2],s[-1]) in need:
   d[need[s[-2],s[-1]]]=dict(key=key,bytes=x['size'],offset=pos,sha256=x['sha256'],format='tar')
  pos+=math.ceil(x['size']/512)*512
 return d
d={}
for part in ThreadPoolExecutor(5).map(shard,range(608,654)):d.update(part)
print('Train point clouds',len(d))
assert len(d)==40
dump(D/'pilot_pc',d)
