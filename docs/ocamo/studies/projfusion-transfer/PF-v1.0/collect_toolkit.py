import sys,os,time,requests,hashlib,json,re,concurrent.futures as cf,traceback,io,tarfile
from pathlib import Path
base=Path('/kaggle/temp/pf')
base.mkdir(parents=True,exist_ok=True)
def digest(stream):
 h=hashlib.sha256()
 for b in stream:h.update(b)
 return h.hexdigest()
def attempt(fn):
 for i in range(3):
  try:return fn()
  except Exception:
   if i==2: raise
   time.sleep(2**i)
def err(e):
 return type(e).__name__+':'+str(getattr(getattr(e,'response',None),'status_code',''))+':'+str(traceback.extract_tb(e.__traceback__)[-1].lineno)
def download(url,p):
 def transfer():
  with requests.get(url,timeout=(18,95),stream=True) as r:
   r.raise_for_status()
   with p.open('wb') as f:
    for b in r.iter_content(1048576):f.write(b)
   if not r.headers.get('Content-Encoding') and 'Content-Length' in r.headers: assert p.stat().st_size==int(r.headers['Content-Length'])
   assert p.stat().st_size>0
 attempt(transfer)
def upload(name,p):
 put,get=GRANTS[name]
 with p.open('rb') as f:sha=digest(iter(lambda:f.read(1048576),b''))
 def send():
  with p.open('rb') as f,requests.put(put,data=f,timeout=(20,240)) as r:r.raise_for_status()
 def check():
  with requests.get(get,timeout=(20,120),stream=True) as r:
   r.raise_for_status()
   assert digest(r.iter_content(1048576))==sha
 attempt(send);attempt(check)
 return dict(sha256=sha,bytes=p.stat().st_size,readback=True)
def record(name,obj):
 p=base/name
 p.write_text(json.dumps(obj,sort_keys=True,indent=2))
 return upload(name,p)
target="https://developer.download.nvidia.com/compute/cuda/redist/"
manifest="redistrib_11.8.0.json"
f=base/manifest
download(target+manifest,f)
spec=json.loads(f.read_text())
out={manifest:dict(upload(manifest,f),source=target+manifest)}
def fetch(package):
 try:
  d=spec[package]['linux-x86_64']
  url=target+d['relative_path']
  n=package+'.tar.xz'
  p=base/n
  download(url,p)
  with p.open('rb') as v:h=digest(iter(lambda:v.read(1048576),b''))
  assert h==d['sha256'] and int(d['size'])==p.stat().st_size
  out[n]=dict(upload(n,p),source=url,version=spec[package]['version'],upstream_sha_ok=True)
 except Exception as e:out[package]={'error':err(e)}
with cf.ThreadPoolExecutor(3) as pool:list(pool.map(fetch,['cuda_nvcc','cuda_cudart','cuda_cccl']))
record('toolkit.json',out)
print('Verified compiler components',len([n for n in out if out[n].get('upstream_sha_ok')]))
