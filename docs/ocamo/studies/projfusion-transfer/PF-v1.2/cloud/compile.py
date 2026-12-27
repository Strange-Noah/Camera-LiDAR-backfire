import io, json, pathlib, hashlib, os, time, traceback, requests, sys, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
base=Path('/tmp/pf12')
base.mkdir(parents=True,exist_ok=True)
def request_url(method,url,**kw):
    for n in range(3):
        try:
            r=requests.request(method,url,timeout=(15,120),**kw)
            r.raise_for_status()
            return r
        except Exception as exc:
            if n==2:
                raise RuntimeError('transfer '+str(getattr(getattr(exc,'response',None),'status_code',0))) from None
            time.sleep(2**n)
def sha(b):return hashlib.sha256(b).hexdigest()
def getkey(key):return request_url('GET',links[key]).content
def emit(name,obj):
    b=json.dumps(obj,sort_keys=True,ensure_ascii=False,indent=2).encode()
    write,read=outlinks[name]
    request_url('PUT',write,data=b).close()
    assert request_url('GET',read).content==b
    print('verified',name,len(b),sha(b),flush=True)
def brief(e):
    return [type(e).__name__,[(Path(v.filename).name,v.lineno) for v in traceback.extract_tb(e.__traceback__)[-5:]]]

import subprocess as sp,tarfile,sysconfig,glob,re
from concurrent.futures import as_completed
start=time.monotonic()
report={'steps':{},'state':'begin'}
def mark(stage,**more):
    report['state']=stage
    report.update(more)
    report['elapsed_s']=round(time.monotonic()-start,2)
    print(stage,report['elapsed_s'],flush=True)
    emit(stage+'.json',report)
def grab(item):
    k,record=item
    target=base/'src'/k
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.is_file() and target.stat().st_size==record['bytes']:
        h=hashlib.sha256()
        with target.open('rb') as stream:
            for chunk in iter(lambda:stream.read(2097152),b''):h.update(chunk)
        if h.hexdigest()==record['sha256']:return k
    for n in range(3):
        try:
            h=hashlib.sha256()
            with request_url('GET',links[k],stream=True) as r, target.open('wb') as out:
                for b in r.iter_content(2**20):
                    h.update(b);out.write(b)
            if h.hexdigest()==record['sha256'] and target.stat().st_size==record['bytes']:
                return k
        except Exception: pass
    raise ValueError('bad asset '+k)
def logtail(t):
    lines=t.splitlines()
    chosen=[l[-480:] for l in lines if re.search(r'error|fatal|undefined|unsupported|failed|exception|not found',l,re.I)]
    return (chosen[:8]+[l[-380:] for l in lines[-4:]])[-12:]
def execute():
    (base/'prepare.py').write_text(prepare)
    (base/'artifacts.json').write_text(json.dumps(manifest))
    (base/'target.txt').write_text(requirements)
    gpu_info=sp.run(['nvidia-smi','--query-gpu=name,driver_version,compute_cap','--format=csv,noheader'],text=True,capture_output=True)
    assert gpu_info.returncode==0
    arch=gpu_info.stdout.splitlines()[0].split(',')[-1].strip()
    assert re.fullmatch(r'\d+\.\d',arch)
    gcc=next((x for x in ('-11','-10','-9','') if shutil.which('g++'+x)),None)
    assert gcc is not None
    mark('machine',gpu=gpu_info.stdout.strip(),host_compiler=sp.check_output(['g++'+gcc,'-dumpfullversion'],text=True).strip(),disk_gb=shutil.disk_usage(base).free/1e9)
    with ThreadPoolExecutor(5) as pool:
        completed=list(pool.map(grab,manifest['objects'].items()))
    work=base/'work_b'
    mark('assets',n_assets=len(completed))
    sp.run([sys.executable,str(base/'prepare.py'),str(base/'src'),str(work)],check=True)
    py=work/'runtime/python/bin/python3'
    prj=work/'ProjFusion'
    cuda=work/'cuda'
    cuda.mkdir()
    for name in ['cuda_nvcc','cuda_cudart','cuda_cccl']:
        shutil.copytree(work/name,cuda,dirs_exist_ok=True,symlinks=True)
    if not (cuda/'lib64').exists():(cuda/'lib64').symlink_to(cuda/'lib')
    assert (cuda/'bin/nvcc').exists()
    if (Path('/usr/local/cuda-11.8/include/cublas_v2.h')).exists():
        cuda=Path('/usr/local/cuda-11.8')
    cxx=shutil.which('g++'+gcc)
    cc=shutil.which('gcc'+gcc)
    env=dict(HOME=str(work),TORCH_HOME=str(work/'torch'),CUDA_HOME=str(cuda),
             PATH=f'{py.parent}:{cuda}/bin:/usr/bin:/bin',PYTHONNOUSERSITE='1',PIP_NO_INDEX='1',
             PIP_NO_CACHE_DIR='1',PIP_DISABLE_PIP_VERSION_CHECK='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
             MAX_JOBS='5',CC=cc,CXX=cxx,TORCH_CUDA_ARCH_LIST=arch,CXXFLAGS='-g0',CFLAGS='-g0',
             LD_LIBRARY_PATH=str(cuda/'lib64')+':'+os.environ.get('LD_LIBRARY_PATH',''),
             TORCH_EXTENSIONS_DIR=str(work/'extensions'),PYTHONUNBUFFERED='1',CUDA_VISIBLE_DEVICES='0')
    if int(report['host_compiler'].split('.')[0])>11:env['NVCC_PREPEND_FLAGS']='-allow-unsupported-compiler'
    def run(name,argv,path=prj,optional=False):
        now=time.monotonic()
        t=sp.run(argv,cwd=path,env=env,stdout=sp.PIPE,stderr=sp.STDOUT,text=True,errors='replace')
        report['steps'][name]=dict(code=t.returncode,seconds=round(time.monotonic()-now,2),lines=logtail(t.stdout))
        print(name,t.returncode,flush=True)
        if not optional and t.returncode:raise RuntimeError(name)
        return t
    run('nvcc',['nvcc','--version'])
    run('pip',[py,'-m','pip','install','--no-index','--no-compile','--find-links',work/'wheels','-r',base/'target.txt','knn-cuda==0.2+pf619617b'])
    run('check',[py,'-m','pip','check'])
    run('torch',[py,'-c','import torch;print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name());assert torch.cuda.is_available();print(torch.ones(1,device="cuda").item())'])
    site=work/'runtime/python/lib/python3.10/site-packages'
    for header in ([] if cuda.is_absolute() and str(cuda).startswith('/usr/local/') else (site/'nvidia').glob('*/include')):
        shutil.copytree(header,cuda/'include',dirs_exist_ok=True,ignore=lambda d,ns:[n for n in ns if (cuda/'include'/n).is_file()])
    p2=work/'pointnet2/pointnet2_ops_lib'
    env['PYTHONPATH']=str(p2)+':'+str(prj)
    setup=p2/'setup.py'
    src=setup.read_text()
    patched=re.sub('(?m)^os.environ\\["TORCH_CUDA_ARCH_LIST"\\] = .*$', '# Device arch supplied by runner',src)
    assert src!=patched
    setup.write_text(patched)
    report['arch_patch']=[sha(src.encode()),sha(patched.encode())]
    mark('installed')
    run('csrc',[py,'setup.py','build_ext','--inplace'],prj/'models/tools/csrc',True)
    mark('csrc')
    run('pointnet',[py,'setup.py','build_ext','--inplace'],p2,True)
    mark('pointnet')
    run('chamfer',[py,'setup.py','build_ext','--inplace'],prj/'models/pointgpt/chamfer_dist',True)
    env['PYTHONPATH']+=':'+str(prj/'models/pointgpt/chamfer_dist')
    run('knn',[py,'-c','import torch,knn_cuda; x=torch.randn(1,32,3,device="cuda");d,i=knn_cuda.KNN(k=3,transpose_mode=True)(x,x);torch.cuda.synchronize();print(i.shape);assert (i[:,:,0]==torch.arange(32,device="cuda")).all()'],optional=True)
    mark('extensions')
    for fname,content in modules.items():(prj/fname).write_text(content)
    smoke=run('smoke',[py,'check_gpu.py'],optional=True)
    if (prj/'smoke.json').is_file():report['smoke']=json.loads((prj/'smoke.json').read_text())
    ok=all(x['code']==0 for x in report['steps'].values())
    if ok:
        files=sorted([*p2.rglob('pointnet2_ops/_ext*.so'),*(prj/'models/tools/csrc').glob('*.so'),*(prj/'models/pointgpt/chamfer_dist').glob('*.so'),*(work/'extensions').rglob('*.so')])
        patch=base/'compiled.tar.gz'
        report['binaries']={str(f.relative_to(work)):sha(f.read_bytes()) for f in files}
        with tarfile.open(patch,'w:gz') as tar:
            for path in files:tar.add(path,arcname=str(path.relative_to(work)))
        put_url,get_url=outlinks['compiled.tar.gz']
        data=patch.read_bytes()
        request_url('PUT',put_url,data=data).close()
        assert sha(request_url('GET',get_url).content)==sha(data)
        report['bundle']={'sha256':sha(data),'bytes':len(data)}
    mark('done',ok=ok)
try:execute()
except Exception as e:
    mark('error',failure=brief(e),description=str(e)[:170] if isinstance(e,(ValueError,RuntimeError)) and 'http' not in str(e) else None)
    raise RuntimeError('build did not finish') from None
