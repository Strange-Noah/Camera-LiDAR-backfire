from bind import *
from concurrent.futures import ThreadPoolExecutor
def find():
 idx,h=index();m=json.loads(Path('matched.json').read_bytes())
 missing=set(m['files'])-set(m['matches'])
 def probe(i):
  o=idx[i]
  if o['kind']!='tar' or not o['members'] or o['members']['bytes']>5000000:return []
  b=gzip.decompress(sub(o['members']))
  if not any(name.encode() in b for name in missing):return []
  off=0;out=[]
  for l in b.splitlines():
   r=json.loads(l);n=int(r['size']);p=r['path']
   if Path(p).name in missing:
    out.append(dict(id=i,name=Path(p).name,location=Path(p).parts[-3:-1],ref=dict(key=o['object']['key'],offset=off+1536,bytes=n,sha256=r['sha256']),index=o['members']))
   off+=1536+512*((n+511)//512)
  assert 1024<=o['object']['bytes']-off<=11264
  return out
 hits=[]
 with ThreadPoolExecutor(6) as pool:
  for part in [list(range(603,645))+list(range(653,719)),list(range(719,len(idx))),list(range(602))]:
   for a in pool.map(probe,part):hits+=a
   print('metadata index checks',len(part),'hits',[(x['id'],x['location'][-1]=='LIDAR_TOP')for x in hits],flush=True)
   Path('extra.json').write_bytes(enc(hits))
   if {z['name']for z in hits}==missing:break
if __name__=='__main__':find()
