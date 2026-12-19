import os,sys,time,json,hashlib,subprocess,copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from botocore.session import Session
from botocore.config import Config
from plan11 import *
root='projects/ocamo/sparse-geometric-response/'
bucket='ocamo-research'
r=Session(profile='r2-ocamo').create_client('s3',region_name='auto',endpoint_url=os.environ['OCAMO_ENDPOINT'],config=Config(signature_version='s3v4',retries={'total_max_attempts':3},max_pool_connections=10))
def sha(b):return hashlib.sha256(b).hexdigest()
def raw(k,rg=None):
 for i in range(3):
  try:
   with r.get_object(Bucket=bucket,Key=k,**({'Range':rg} if rg else {}))['Body'] as b:return b.read()
  except Exception:
   if i==2:raise
   time.sleep(2+i)
def read(ref):
 b=raw(ref['key']);assert sha(b)==ref['sha256'] and len(b)==ref.get('bytes',len(b));return b
def get(ref):return json.loads(read(ref))
def listing(prefix):
 return [i for p in r.get_paginator('list_objects_v2').paginate(Bucket=bucket,Prefix=root+prefix) for i in p.get('Contents',[])]
def dump(path,d):Path(path).write_text(json.dumps(d,default=str,allow_nan=False))
def load(path):return json.loads(Path(path).read_text())
def persist(label,payload):
 b=json.dumps(payload,sort_keys=True,allow_nan=False,default=str).encode()
 ref=dict(key=root+label+'_'+sha(b)[:12]+'.json',bytes=len(b),sha256=sha(b))
 try:r.put_object(Bucket=bucket,Key=ref['key'],Body=b,IfNoneMatch='*')
 except r.exceptions.ClientError as e:
  if e.response['ResponseMetadata']['HTTPStatusCode']!=412:raise
 assert read(ref)==b
 return ref
def hashid(a):return hashlib.sha256(json.dumps(a,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def rg(v):return {'Range':f"bytes={v['offset']}-{v['offset']+v['bytes']-1}"} if 'offset' in v else {}
def cli(*a):
 p=subprocess.run(['kaggle','-W',*a],capture_output=True,text=True,timeout=180)
 if p.returncode:raise RuntimeError(a[:2],(p.stdout+p.stderr)[:260].split('https:')[0])
 return p.stdout.strip()
