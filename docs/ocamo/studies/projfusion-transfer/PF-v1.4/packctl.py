from cloud import *
from pathlib import Path
import concurrent.futures as cf,time,base64,zlib,subprocess
from design import check
base='projects/ocamo/projfusion/PF-v1.4/'
def sign(key,w=False,ttl=7800):
 assert key.startswith(base) or not w
 return s.generate_presigned_url('put_object' if w else 'get_object',Params=dict(Bucket=B,Key=key),ExpiresIn=ttl)
def put(key,b):
 assert key.startswith(base)
 s.put_object(Bucket=B,Key=key,Body=b,IfNoneMatch='*')
 assert get(key)==b
def enc(x):return json.dumps(x,sort_keys=True,separators=(',',':')).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def sources():
 files={}
 for d,ns in [('v12','prepare pf_adapter'),('v13','scene online13 layout trusted transport'),('pf14','design rows14 pack14')]:
  for n in ns.split():
   p=Path(d,n+'.py')
   files[p.name]=p.read_text()
 return files
def prep(tag):
 prefix=base+tag+'/'
 with cf.ThreadPoolExecutor(4) as ex:
  src=json.load(open('ds/archives.json'))
  f=ex.submit(get,src['registry'].split(B+'/')[1],src['registry_sha256'])
  g=ex.submit(meta,'pf13-1227meta/rotations.json')
  p=ex.submit(meta,'pf13-1227plan/plan.json')
  z=ex.submit(s.list_objects_v2,Bucket=B,Prefix=prefix,MaxKeys=1)
  data=json.loads(f.result())['archives']
  plan=p.result();grid=g.result()
  assert z.result()['KeyCount']==0
 record=check(plan,grid)
 a,m=data[0],data[12]
 assert a['name']=='v1.0-trainval01_blobs.tgz' and len(m['parts'])==1
 n=a['receipt'][:-5]+'.names'
 assert s.head_object(Bucket=B,Key=n)['ContentLength']==a['members']['nonempty']*16
 code=sources()
 spec=dict(test_design=record,usage='T565 dev only. Two complete scenes. No test.',parent='5ce6895d75ec00ba53ae317cdc832f66abe174b4',input_sha256=src['registry_sha256'],modules={k:sha(v.encode()) for k,v in code.items()},tag=tag)
 freeze=sha(enc(spec))
 out={k:[sign(prefix+k,True),sign(prefix+k)] for k in ('input0','input1','score0','score1','report')}
 payload=dict(freeze=freeze,names=[sign(n),a['members']['sha256']],metadata=[sign(m['parts'][0]['key']),m['sha256']],parts=[[sign(x['key']),x['sha256']] for x in a['parts']],archive=a['sha256'],grid=grid,plan={k:v for k,v in plan.items() if v['cohort']=='T565'},split='trainval',out=out,state=sign(prefix+'state',True))
 return spec,code,payload
