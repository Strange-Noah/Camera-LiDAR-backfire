import json,hashlib,os,sys,time,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from botocore.session import Session
from botocore.config import Config
root='projects/ocamo/sparse-geometric-response/'
bucket='ocamo-research'
r=Session().create_client('s3',endpoint_url=os.environ['OCAMO_R2_ENDPOINT'],region_name='auto',config=Config(signature_version='s3v4'))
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
def obj(key):
 b=raw(root+key);assert sha(b)[:12]==key[-17:-5];return json.loads(b)
def listing(prefix):
 return [i for p in r.get_paginator('list_objects_v2').paginate(Bucket=bucket,Prefix=root+prefix) for i in p.get('Contents',[])]
def dump(path,d):Path(path).write_text(json.dumps(d,default=str,allow_nan=False))
def load(path):return json.loads(Path(path).read_text())
