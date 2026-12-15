from control import *
import math
from prep import one
keys=load('ctx/members');o=load('ctx/objs')
d={}
for k in (718,719):
 key=o[keys[k].split('/')[-1].split('.')[0]]
 step=1536 if raw(key,'bytes=0-1535')[156:157]==b'x' else 512
 pos=0
 for ln in gzip.decompress(raw(keys[k])).splitlines():
  x=json.loads(ln);pos+=step
  for name in ('calibrated_sensor','ego_pose'):
   if x['path'].endswith('/'+name+'.json'):d[name]=dict(key=key,bytes=x['size'],offset=pos,sha256=x['sha256'])
  pos+=math.ceil(x['size']/512)*512
d['sample_data']=load('joint/VALIDATIONCAMERA.json')['sample_data_source']
print(len(json.loads(getb(d['calibrated_sensor']))),raw(d['sample_data']['key'],'bytes=0-4'))
for i in range(24):d['g'+str(i)]=job('III',i)[1]['geometry']
dump('ctx/metadata.refs',d)
