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
import subprocess,shutil,sys,tarfile,zipfile
wheel_dir=base/'whl'
wheel_dir.mkdir(exist_ok=True)
requirements="# Proposed Linux x86_64 CPython 3.10 / CUDA 11.8 restoration target.\n# Check the actual resolved wheel list and any missing artifacts before use.\ntorch==2.6.0+cu118\ntorchvision==0.21.0+cu118\nxformers==0.0.29.post3\neasydict\nmatplotlib\nnumpy==1.26.4\nnuscenes-devkit==1.1.11\nopen3d==0.19.0\npandas\nPillow\npykitti\npyquaternion\nPyYAML\npyyaml-include>=2,<3\nscipy\nsetuptools<81\ntermcolor\ntimm\ntqdm\nprodigyopt\neinops\nninja\nwheel\npackaging\n"
target=base/'target.in'
target.write_text(requirements)
out={'requirements':requirements,'files':{},'parts':{},'attempts':[]}
def log_tail(t):
 return [re.sub(r'https?://\S+','[source]',s)[:260] for s in t.splitlines() if 'ERROR' in s or 'WARNING' in s or 'Problem' in s][-7:]
def fetch_py():
 for date in ('20250612','20250712','20250818'):
  url='https://github.com/astral-sh/python-build-standalone/releases/download/'+date+'/cpython-3.10.18%2B'+date+'-x86_64-unknown-linux-gnu-install_only.tar.gz'
  p=base/'python310.tar.gz'
  try:
   download(url,p)
   with tarfile.open(p,'r:gz') as tar: tar.extractall(base,filter='data')
   py=base/'python/bin/python3'
   assert '3.10.18' in subprocess.check_output([str(py),'--version'],text=True)
   out['python']=dict(upload(p.name,p),source=url)
   return [str(py),'-m','pip','download','--disable-pip-version-check']
  except Exception as exc:out.setdefault('python_errors',[]).append(err(exc))
 return [sys.executable,'-m','pip','download','--disable-pip-version-check','--python-version','3.10']
def collect():
 pip=fetch_py()
 record('bootstrap.json',out)
 cmd=pip+['--only-binary=:all:','--retries','2','--timeout','65','-d',str(wheel_dir),'--index-url','https://pypi.org/simple']
 # prefer the three matching PyTorch wheels, without altering the index for unrelated names
 direct=['torch==2.6.0+cu118','torchvision==0.21.0+cu118','xformers==0.0.29.post3']
 for req in direct:
  p=subprocess.run(pip+['--only-binary=:all:','--no-deps','--retries','2','--timeout','70','-d',str(wheel_dir),'--index-url','https://download.pytorch.org/whl/cu118',req],capture_output=True,text=True,timeout=740)
  out['attempts'].append([req,p.returncode,log_tail(p.stderr)])
  if req.startswith('torch=='):record('torch.json',out)
 record('cuda.json',out)
 spec=[str(p) for p in wheel_dir.glob('*.whl')]
 rest=[x for x in requirements.splitlines() if x and not x.startswith('#') and x not in direct]
 if not any('torch-' in Path(p).name for p in spec):rest=[x for x in rest if x not in ('timm','prodigyopt')]
 p=subprocess.run(cmd+spec+rest,capture_output=True,text=True,timeout=1350)
 out['attempts'].append(['resolve',p.returncode,log_tail(p.stderr)])
 record('resolution.json',out)
 if p.returncode:
  def simple(req):
   p=subprocess.run(cmd+['--no-deps',req],capture_output=True,text=True,timeout=240)
   return [req,p.returncode,log_tail(p.stderr)]
  with cf.ThreadPoolExecutor(4) as t:out['fallback']=list(t.map(simple,rest))
 else:
  offline=pip+['--no-index','--find-links',str(wheel_dir),'--only-binary=:all:','-d',str(wheel_dir),'-r',str(target)]
  q=subprocess.run(offline,capture_output=True,text=True,timeout=180)
  out['offline']=[q.returncode,log_tail(q.stderr)]
def pack():
 parts=[];size=0
 for f in sorted(wheel_dir.glob('*.whl')):
  assert zipfile.is_zipfile(f)
  if not parts or size+f.stat().st_size>380*1024**2:parts.append([]);size=0
  size+=f.stat().st_size
  parts[-1].append(f)
 def store_group(pair):
  i,group=pair
  name='w%02d.tar'%i
  p=base/name
  with tarfile.open(p,'w') as tar:
   for f in group:
    with f.open('rb') as r:h=digest(iter(lambda:r.read(1024*1024),b''))
    out['files'][f.name]=dict(part=name,sha256=h,bytes=f.stat().st_size)
    tar.add(f,arcname=f.name)
  try:out['parts'][name]=upload(name,p)
  except Exception as exc:out['parts'][name]={'error':err(exc)}
 with cf.ThreadPoolExecutor(4) as t:list(t.map(store_group,enumerate(parts)))
try:collect()
except Exception as exc:out['failed']=err(exc)
try:pack()
except Exception as exc:out['pack_error']=err(exc)
record('wheels.json',out)
print('archived',len(out['files']),len(out['parts']))
