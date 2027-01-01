from pathlib import Path
import sys,os,hashlib,json,time,datetime as dt,urllib.request as u,urllib.error as ue,tomllib
HERE=Path(__file__).resolve().parent
TAG='sgr-screen01-2c35ed5-a'
BASE='projects/ocamo/sparse-geometric-response/selection-v1/screen/'
P=BASE+TAG+'/'
B='ocamo-research'
REV='2c35ed56f7a30064edfc84aa8e5e7723b876d0c6'
def sha(b):return hashlib.sha256(b).hexdigest()
def meta(b):return dict(sha256=sha(b),bytes=len(b))
def enc(x):return json.dumps(x,allow_nan=False,separators=(',',':'),sort_keys=True).encode()
def pretty(x):return (json.dumps(x,allow_nan=False,indent=2,sort_keys=True,ensure_ascii=False)+'\n').encode()
def iso(t=None):return dt.datetime.fromtimestamp(time.time() if t is None else t,dt.timezone.utc).isoformat(timespec='seconds')
def client():
 import boto3
 from botocore.config import Config
 return boto3.Session(profile_name='r2-ocamo').client('s3',region_name='auto',endpoint_url=os.environ['OCAMO_ENDPOINT'],config=Config(signature_version='s3v4',s3={'addressing_style':'path'},connect_timeout=8,read_timeout=45,retries={'total_max_attempts':4}))
class R2:
 def __getattr__(self,k):
  if 'conn' not in self.__dict__:self.conn=client()
  return getattr(self.conn,k)
s=R2()
def get(k,h=None):
 with s.get_object(Bucket=B,Key=k)['Body'] as f:b=f.read()
 if h:assert sha(b)==h,k.split('/')[-1]
 return b
def inventory(prefix=P):
 return {v['Key'][len(prefix):]:v['Size'] for page in s.get_paginator('list_objects_v2').paginate(Bucket=B,Prefix=prefix) for v in page.get('Contents',[])}
def put(k,b):
 assert k.startswith(P) or k.startswith(BASE+'temporary/'+TAG+'-')
 try:s.put_object(Bucket=B,Key=k,Body=b,IfNoneMatch='*')
 except Exception as e:
  if getattr(e,'response',{}).get('ResponseMetadata',{}).get('HTTPStatusCode')!=412:raise
 assert get(k,sha(b))==b
 return dict(key=k,**meta(b))
def api(path,obj=None,delete=False,timeout=18):
 token=tomllib.loads((Path.home()/'.runpod/config.toml').read_text())['apikey']
 req=u.Request('https://api.runpod.io/v2/'+path,enc(obj) if obj is not None else None,headers={'Content-Type':'application/json','Authorization':'Bearer '+token},method='DELETE' if delete else ('POST' if obj is not None else 'GET'))
 with u.urlopen(req,timeout=timeout) as f:b=f.read()
 return json.loads(b) if b else {}
def pods():
 x=api('pods');assert not x['pagination']['hasNextPage']
 return x['pods']
def lookup(pid):
 try:return api('pods/'+pid,timeout=10)
 except ue.HTTPError as e:
  if e.code!=404:raise
  return None
