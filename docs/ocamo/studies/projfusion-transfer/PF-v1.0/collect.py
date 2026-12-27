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
URLS={
 "projfusion.tar.gz": "https://codeload.github.com/gitouni/ProjFusion/tar.gz/30236d6b3cc339d2515a04357555633a231ae650",
 "dinov2.tar.gz": "https://codeload.github.com/facebookresearch/dinov2/tar.gz/7764ea0f912e53c92e82eb78a2a1631e92725fc8",
 "pointnet2.tar.gz": "https://codeload.github.com/erikwijmans/Pointnet2_PyTorch/tar.gz/b5ceb6d9ca0467ea34beb81023f96ee82228f626",
 "nusc_r10_t0.5.yml": "https://github.com/gitouni/ProjFusion/releases/download/pretrained-model/nusc_r10_t0.5.yml",
 "model_nusc_r10_t0.5.pth": "https://github.com/gitouni/ProjFusion/releases/download/pretrained-model/model_nusc_r10_t0.5.pth",
 "nusc_pointgpt_tiny.pth": "https://github.com/gitouni/ProjFusion/releases/download/pointgpt-weights/nusc_pointgpt_tiny.pth",
 "kitti_pointgpt_tiny.pth": "https://github.com/gitouni/ProjFusion/releases/download/pointgpt-weights/kitti_pointgpt_tiny.pth",
 "dinov2_vits14_pretrain.pth": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
 "KNN_CUDA-0.2-py3-none-any.whl": "https://github.com/unlimblue/KNN_CUDA/releases/download/0.2/KNN_CUDA-0.2-py3-none-any.whl",
 "paper.pdf": "https://arxiv.org/pdf/2603.29414"
}
def fetch(item):
 name,url=item
 p=base/name
 try:
  download(url,p)
  with p.open('rb') as f:magic=f.read(8)
  if name.endswith('.tar.gz'):assert magic.startswith(b'\x1f\x8b')
  if name.endswith('.whl'):assert magic.startswith(b'PK')
  if name.endswith('.pth'):assert p.stat().st_size>500000
  if name.endswith('.yml'):assert b'CAM_FRONT' in p.read_bytes()
  if name.endswith('.pdf'):assert magic.startswith(b'%PDF')
  return name,dict(upload(name,p),source=url)
 except Exception as e:return name,dict(error=err(e),source=url)
with cf.ThreadPoolExecutor(5) as pool: result=dict(pool.map(fetch,URLS.items()))
record('assets.json',result)
print('Verified files',sum('sha256' in v for v in result.values()))
