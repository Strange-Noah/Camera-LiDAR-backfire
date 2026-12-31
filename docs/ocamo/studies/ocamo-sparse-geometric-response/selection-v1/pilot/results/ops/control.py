"""Bounded SGR controller. Uses the existing OCAMO_ENDPOINT and r2-ocamo configuration."""
from pathlib import Path
import email.utils,sys,os,json,hashlib,time,urllib.request as u,urllib.error as ue,tomllib,datetime as dt
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'src/pilot'))
from inputs import REG,BUCKET as B,ROOT,NEEDED,TRACK,encode,sha,require
REV='b3126edd098b2f630b97996c5c0d97db8a320096'
TAG='sgr-v1-72-b3126ed-01'
BASE=ROOT+'selection-v1/pilot/'
P=BASE+TAG+'/'
def client():
 import boto3
 from botocore.config import Config
 return boto3.Session(profile_name='r2-ocamo').client('s3',region_name='auto',endpoint_url=os.environ['OCAMO_ENDPOINT'],config=Config(signature_version='s3v4',s3={'addressing_style':'path'},connect_timeout=6,read_timeout=18,retries={'total_max_attempts':3}))
class R2:
 def __getattr__(self,k):
  if '_s3' not in self.__dict__:self._s3=client()
  return getattr(self._s3,k)
s=R2()
def get(key,h=None):
 with s.get_object(Bucket=B,Key=key)['Body'] as r:b=r.read()
 if h:require(sha(b)==h,'digest')
 return b
def put(key,b):
 require(key.startswith(P) or key.startswith(BASE+'temporary/'+TAG+'-'),'scope')
 s.put_object(Bucket=B,Key=key,Body=b,IfNoneMatch='*')
 require(get(key)==b,'R2 readback')
def api(path,obj=None,delete=False,timeout=18):
 token=tomllib.loads((Path.home()/'.runpod/config.toml').read_text())['apikey']
 req=u.Request('https://api.runpod.io/v2/'+path,encode(obj) if obj is not None else None,headers={'Content-Type':'application/json','Authorization':'Bearer '+token},method='DELETE' if delete else ('POST' if obj is not None else 'GET'))
 with u.urlopen(req,timeout=timeout) as f:b=f.read()
 return json.loads(b) if b else {}
def pods():
 x=api('pods')
 require(not x['pagination']['hasNextPage'],'inventory incomplete')
 return x['pods']
def catalog():return api('catalog/cpus?include=AVAILABILITY&product=POD&vcpuCount=2')['cpus']
def st(t=None):return dt.datetime.fromtimestamp(time.time() if t is None else t,dt.timezone.utc).isoformat(timespec='seconds')
def meta(b):return dict(bytes=len(b),sha256=sha(b))
def registration():
 b=get(ROOT+'ABC-v1.1/REGISTRATION_'+REG[:12]+'.json',REG)
 assert len(b)==4023369
 d=json.loads(b);a,refs=d['inputs'][str(TRACK)]
 assert TRACK==72 and TRACK in d['config']['inner'] and d['config']['test_locked']
 assert a['track']['partition']=='train' and int(a['i'])==72 and len(set(a['track']['tokens']))==40
 return {k:refs[k] for k in NEEDED},d['config']
def inventory():
 r=s.list_objects_v2(Bucket=B,Prefix=P)
 assert not r['IsTruncated']
 assert abs(time.time()-email.utils.parsedate_to_datetime(r['ResponseMetadata']['HTTPHeaders']['date']).timestamp())<15
 return {x['Key'][len(P):]:x['Size'] for x in r.get('Contents',[])}
def check_inputs():
 from concurrent.futures import ThreadPoolExecutor
 import scale
 refs,cfg=registration()
 assert scale.counts(cfg)==json.loads((HERE/'src/pilot/scale.json').read_bytes())
 def check(name):
  v=refs[name]
  req=dict(Bucket=B,Key=v['key'])
  if 'offset' in v:req['Range']='bytes=%d-%d'%(v['offset'],v['offset']+v['bytes']-1)
  r=s.get_object(**req)
  if 'Range' in req:assert r['ResponseMetadata']['HTTPStatusCode']==206
  assert r['ContentLength']==v['bytes']
  h=hashlib.sha256()
  with r['Body'] as f:
   for chunk in iter(lambda:f.read(262144),b''):h.update(chunk)
  assert h.hexdigest()==v['sha256'],name
  return {k:v[k] for k in ['bytes','sha256']}
 with ThreadPoolExecutor(4) as ex:m=dict(zip(NEEDED,ex.map(check,NEEDED)))
 print('input readbacks',len(m),sum(v['bytes']for v in m.values()),'ranged',sum('offset' in v for v in refs.values()),flush=True)
 (HERE/'input-hashes.json').write_bytes(encode(m))
def inspect():
 for fn in ('resources','catalog','balance','prior','inputs'):
  try:
   if fn=='resources':
    ps=pods()
    print('active total',len(ps),'matching',len([p for p in ps if p['name']==TAG or p['name'].startswith('sgr-v1-72')]))
   if fn=='catalog':
    print([(x['id'],x['vcpu']['min'],x['price']['securePerVcpu'],x['ramGbPerVcpu'],x['maxContainerDiskGbPerVcpu'],x.get('availability'),len(x.get('dataCenters',[]))) for x in catalog()])
   if fn=='balance':
    z=api('billing/balance')
    print('sufficient for half-hour minimum flavor',z['balanceAmount']>=.1 or z['billingMode'].lower()=='postpaid')
   if fn=='prior':
    print('prior experiment prefixes',len(s.list_objects_v2(Bucket=B,Prefix=BASE,Delimiter='/').get('CommonPrefixes',[])),'target objects',len(inventory()))
   if fn=='inputs':check_inputs()
  except Exception as e:print('error',fn,type(e).__name__,getattr(e,'code',None),getattr(e,'response',{}).get('Error',{}).get('Code'),flush=True)
if __name__=='__main__':inspect()
