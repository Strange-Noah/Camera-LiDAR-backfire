"""R2 recovery & inventory. Use an authorized administrator session. Does not download sensor data."""
import pathlib, hashlib, os, json, re
import botocore.session
from botocore.config import Config
root=pathlib.Path(__file__).resolve().parent
s=botocore.session.get_session().create_client('s3',region_name='auto',config=Config(signature_version='s3v4',s3={'addressing_style':'path'}))
bucket=os.environ['NUSCENES_BUCKET']
new=os.environ['NUSCENES_PREFIX'].rstrip('/')+'/'
def get(k):
    return s.get_object(Bucket=bucket,Key=k)['Body'].read()
def sha(b):return hashlib.sha256(b).hexdigest()
def put(k,b):
    if not k.startswith(new):raise ValueError('prefix')
    s.put_object(Bucket=bucket,Key=k,Body=b,IfNoneMatch='*')
    if get(k)!=b:raise ValueError('readback')
def sign(k,w=False,ttl=2700):
    if not k.startswith(new) and not (not w and k==meta):raise ValueError('scope')
    return s.generate_presigned_url('put_object' if w else 'get_object',Params={'Bucket':bucket,'Key':k},ExpiresIn=ttl)
import math,datetime,concurrent.futures as cf,base64,zlib
files=json.loads((root/'sources.json').read_text())
meta=os.environ['NUSCENES_TRAINVAL_META_KEY']
mh='db48746b10e3544d5ef619eaa3d687e3960626fe1b4422ed856711da5aa7325b'
groups=[[11,13,0,3,6,9],[12,1,2,4,5],[7,8,10]]
part=128*2**20
def key(i,j):
 return meta if i==12 else new+'objects/'+files[i]['name']+'/%05d'%j
def n(i):
 return 1 if i==12 else math.ceil(files[i]['size']/part)
def mt(i):
 return key(i,0).rsplit('/',1)[0]+'/' if i!=12 else ''
def keys(ids):return [key(i,j) for i in ids for j in range(n(i))]
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def dump(x):return json.dumps(x,sort_keys=True,separators=(',',':')).encode()
def inventory():
 return {v['Key']:v['Size'] for page in s.get_paginator('list_objects_v2').paginate(Bucket=bucket,Prefix=new+'objects/') for v in page.get('Contents',[])}
def plan(ids,tag,old,ttl=14400,threads=12,real=True):
 tasks=[]
 for i in ids:
  caps=[]
  for j in range(n(i)):
   k=key(i,j)
   expected=min(part,files[i]['size']-j*part) if i!=12 else files[i]['size']
   used=i==12 or old.get(k)==expected
   if not used and k in old:raise RuntimeError("existing wrong size")
   caps.append([sign(k,False,ttl),None if used else sign(k,True,ttl)])
  tasks.append(dict(file=files[i],chunk=part if i!=12 else files[i]['size'],caps=caps,receipt=sign(new+'runs/'+tag+'/'+files[i]['name']+'.json',True,ttl),expected_sha256=mh if i==12 else None))
  if files[i]['name'].endswith('_blobs.tgz'): tasks[-1]['names']=sign(new+'runs/'+tag+'/'+files[i]['name']+'.names',True,ttl)
 payload=dict(tag=tag,progress=sign(new+'runs/'+tag+'/progress.json',True,ttl),threads=threads,tasks=tasks)
 return payload
def pack(env,worker):
 compressed=base64.b64encode(zlib.compress(dump(env),9))
 code='import zlib,base64,json\nenvelope=json.loads(zlib.decompress(base64.b64decode('+repr(compressed)+')))\n'+worker
 compile(code,'transfer.py','exec')
 return code
def dispatch(tag,ids,existing,worker,ttl=14400,threads=12):
 keys0=s.list_objects_v2(Bucket=bucket,Prefix=new+'runs/'+tag+'/',MaxKeys=1)['KeyCount']
 if keys0:raise ValueError('tag already in use')
 envelope=plan(ids,tag,existing,ttl,threads)
 code=pack(envelope,worker)
 spec=dict(tag=tag,ids=ids,version=1,part_bytes=part,created_at=utc(),ttl=ttl,threads=threads,code_sha256=sha(worker.encode()),kind='kaggle-private-cpu',reused=sum(not k[1] for item in envelope['tasks'] for k in item['caps']))
 put(new+'runs/'+tag+'/spec.json',dump(spec))
 submit(tag,code,seconds=ttl-600)
def verified(tag,i,actual):
 spec=json.loads(get(new+'runs/'+tag+'/spec.json'))
 if i not in spec['ids'] or spec['tag']!=tag:raise ValueError('wrong task')
 state=json.loads(get(new+'runs/'+tag+'/progress.json'))
 entry,=[v for v in state['accepted'] if v['name']==files[i]['name']]
 receipt=new+'runs/'+tag+'/'+files[i]['name']+'.json'
 b=get(receipt)
 doc=json.loads(b)
 if doc['file']!=files[i] or sha(b)!=entry['receipt'] or doc['sha256']!=entry['sha256'] or not doc['source_etag_verified']:
  raise ValueError('receipt integrity')
 if i==12 and entry['sha256']!=mh:raise ValueError('prior trainval metadata mismatch')
 if len(doc['parts'])!=n(i):raise ValueError('part count')
 pieces=[]
 offset=0
 for j,(idx,lo,sz,dg) in enumerate(doc['parts']):
  k=key(i,j)
  if idx!=j or lo!=offset or actual.get(k)!=sz or sz<=0 or len(dg)!=64:raise ValueError('part mismatch')
  offset+=sz
  pieces.append(dict(key=k,offset=lo,index=j,bytes=sz,sha256=dg))
 if offset!=files[i]['size']:raise ValueError('aggregate size')
 return dict(**files[i],sha256=doc['sha256'],parts=pieces,receipt=receipt,receipt_sha256=sha(b),metadata_counts=doc.get('counts'),members=doc.get('members'))
def archive_registry(mapping):
 actual=inventory()
 actual[meta]=s.head_object(Bucket=bucket,Key=meta)['ContentLength']
 with cf.ThreadPoolExecutor(6) as pool:
  archives=list(pool.map(lambda i:verified(mapping[i],i,actual),sorted(mapping)))
 total=sum(a['size'] for a in archives)
 missing=[f['name'] for i,f in enumerate(files) if i not in mapping]
 reg=dict(archives=archives,total=total,missing=missing,version=1,complete=not missing,checked_at=utc())
 b=dump(reg)
 k=new+'registry/'+sha(b)+'.json'
 put(k,b)
 return k,sha(b),reg
from kaggle import api
from kaggle.api.kaggle_api_extended import ApiSaveKernelRequest
def submit(tag,code,seconds=1300,sources=[]):
 assert re.fullmatch('[a-z0-9-]+',tag)
 compile(code,'bootstrap.py','exec')
 req=ApiSaveKernelRequest()
 req.slug=os.environ['NUSCENES_KAGGLE_OWNER']+'/ocamo-nus-'+tag
 req.new_title='OCaMo NUS '+tag
 req.text=code
 req.language='python'
 req.kernel_type='script'
 req.is_private=True
 req.enable_gpu=False
 req.enable_tpu=False
 req.enable_internet=True
 req.dataset_data_sources=sources
 req.session_timeout_seconds=seconds
 with api.build_kaggle_client() as k:
  res=k.kernels.kernels_api_client.save_kernel(req)
  print('pushed',tag,len(code),res.ref,getattr(res,'version_number',None),getattr(res,'error','')[:90] if getattr(res,'error',None) else '')
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser()
 p.add_argument('action',choices=['status','submit','register'])
 p.add_argument('--tag')
 p.add_argument('--ids',nargs='+',type=int)
 p.add_argument('--map',help='JSON object mapping archive indices to successful job tags')
 p.add_argument('--allow-authorized-transfer',action='store_true')
 p.add_argument('--ttl',type=int,default=14400)
 p.add_argument('--resilient',action='store_true',help='fall back to shorter HTTP ranges on interruptions')
 p.add_argument('--threads',type=int,default=12)
 args=p.parse_args()
 if args.action=='submit':
  if not args.allow_authorized_transfer:p.error('requires approval for this storage and private CPU scope')
  if not args.tag or not re.fullmatch('[a-z0-9-]+',args.tag):p.error('unique tag required')
  if not args.ids or len(set(args.ids))!=len(args.ids) or not set(args.ids)<=set(range(len(files))):p.error('select unique archive indices')
  if not (900<=args.ttl<=18000 and 1<=args.threads<=16):p.error('invalid capacity')
  dispatch(args.tag,args.ids,inventory(),(root/('resilient_worker.py' if args.resilient else 'indexed_worker.py')).read_text(),args.ttl,args.threads)
 elif args.action=='register':
  if not args.map:p.error('--map required')
  mapping={int(i):t for i,t in json.loads(args.map).items()}
  if not mapping or not set(mapping)<=set(range(len(files))):p.error('invalid registration')
  k,h,result=archive_registry(mapping)
  print(k,h,result['total'],result['missing'])
 else:
  if not args.tag or not re.fullmatch('[a-z0-9-]+',args.tag):p.error('tag required')
  print(get(new+'runs/'+args.tag+'/progress.json').decode())
