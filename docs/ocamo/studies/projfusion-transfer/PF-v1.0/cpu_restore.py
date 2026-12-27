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
import base64,zipfile
knn_filename="knn_cuda-0.2+pf619617b-py3-none-any.whl"
def rebuild_knn():
 # This is an explicitly re-packed version, NOT the unavailable upstream wheel.
 # Avoid importing knn_cuda from setup.py, which unconditionally invokes CUDA JIT.
 src=base/'knn.tar.gz'
 download(SOURCES['knn'],src)
 assert digest([src.read_bytes()])=="b591aacbb506f7901c3b28b57c9c5d6a479e326bf72ac1886edbd65aa5e5f897"
 with tarfile.open(src) as tar:
  fs={i.name.split('/',1)[-1]:i for i in tar if i.isfile()}
  keep=['knn_cuda/__init__.py','knn_cuda/csrc/cuda/knn.cu','knn_cuda/csrc/cuda/knn.cpp']
  layer={n:tar.extractfile(fs[n]).read() for n in keep}
  assert b'__version__ = "0.2"' in layer[keep[0]]
 d='knn_cuda-0.2+pf619617b.dist-info/'
 layer[d+'WHEEL']=b'Wheel-Version: 1.0\nGenerator: PF-recovery\nRoot-Is-Purelib: true\nTag: py3-none-any\n'
 layer[d+'METADATA']=b'Metadata-Version: 2.1\nName: knn-cuda\nVersion: 0.2+pf619617b\nRequires-Dist: numpy\nRequires-Dist: torch>=1.1.0\nRequires-Dist: scikit-learn\n'
 def line(n,b):
  return n+',sha256='+base64.urlsafe_b64encode(hashlib.sha256(b).digest()).decode().rstrip('=')+','+str(len(b))+'\n'
 layer[d+'RECORD']=(''.join(line(n,b) for n,b in layer.items())+d+'RECORD,,\n').encode()
 p=base/knn_filename
 with zipfile.ZipFile(p,'w') as z:
  for n,b in layer.items():z.writestr(zipfile.ZipInfo(n),b)
 with zipfile.ZipFile(p) as z:assert z.testzip() is None
 return dict(upload(p.name,p),filename=p.name,source_hashes={n:digest([layer[n]]) for n in keep},gpu_compiled=False)
import subprocess,sys,shutil
out={}
try:
 out['knn']=rebuild_knn()
except Exception as e:out['knn_error']=err(e)
record('knn.json',out)
def get_obj(n,h):
 p=base/n;download(SOURCES[n],p)
 with p.open('rb') as f:assert digest(iter(lambda:f.read(1048576),b''))==h
 return p
def restore():
 wm=json.loads(get_obj('wheels.json','7cc0c85842eeed819491e4a75b70c3458dc74e22e226f31e09e9627ed00c727e').read_text())
 whl=base/'whl'
 whl.mkdir(exist_ok=True)
 def part(k):
  p=get_obj(k,wm['parts'][k]['sha256'])
  with tarfile.open(p) as arch:
   for info in arch:
    assert info.isfile() and Path(info.name).name==info.name and info.name in wm['files']
    dest=whl/info.name
    with dest.open('wb') as f:shutil.copyfileobj(arch.extractfile(info),f)
    with dest.open('rb') as f:assert digest(iter(lambda:f.read(1048576),b''))==wm['files'][info.name]['sha256']
  p.unlink()
  return k
 with cf.ThreadPoolExecutor(4) as pool:out['parts']=sorted(pool.map(part,wm['parts']))
 out['verified_wheels']=len(list(whl.glob('*.whl')))
 assert out['verified_wheels']==len(wm['files'])
 record('parts.json',out)
 p=get_obj('python310.tar.gz',wm['python']['sha256'])
 with tarfile.open(p) as f:f.extractall(base,filter='data')
 exe=str(base/'python/bin/python3')
 out['python']=subprocess.check_output([exe,'--version'],text=True).strip()
 def run(a):
  env={'HOME':str(base),'PATH':str(base/'python/bin')+':/usr/bin:/bin','PYTHONNOUSERSITE':'1','PIP_NO_INDEX':'1','PIP_NO_CACHE_DIR':'1','PIP_DISABLE_PIP_VERSION_CHECK':'1','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'}
  q=subprocess.run([exe]+a,env=env,cwd=base,timeout=650,capture_output=True,text=True)
  return [q.returncode,q.stdout[-430:],q.stderr[-510:]]
 req=base/'target.in';req.write_text(wm['requirements'])
 out['install']=run(['-m','pip','install','--no-index','--no-compile','--find-links',str(whl),'-r',str(req)]+([knn_filename] if 'knn' in out else []))
 out['check']=run(['-m','pip','check'])
 record('pip.json',out)
 out['import']=run(['-c','import torch,torchvision,timm,open3d,easydict,einops,pykitti,yaml_include,pyquaternion;from nuscenes.nuscenes import NuScenes;print(torch.__version__,torchvision.__version__,torch.version.cuda)'])
 out['knn_gpu_jit']=False
 out['torch_load']=run(['-c','import torch;print(len(torch.load("model_nusc_r10_t0.5.pth",map_location="cpu",weights_only=True)["model"]))']) if get_obj('model_nusc_r10_t0.5.pth','71b28d665da5c8d17f7c93850fd5096c70dce8aeff0830b1702fb6be8525a0c8') else []
try:restore()
except Exception as e:out['error']=err(e)
record('restore.json',out)
print('Finished restoration check')
