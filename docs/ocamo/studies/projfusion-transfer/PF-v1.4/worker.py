"""Private disposable Pod bootstrap. Object-specific expiring grants only."""
import os,sys,time,hashlib,subprocess as sp,traceback,shutil,tempfile,threading,json,gzip
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
root=Path('/tmp/pf14')
sha=lambda x:hashlib.sha256(x).hexdigest()
def dump(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def xfer(url,data=None,digest=None,file=None):
    for j in range(5):
        try:
            with requests.request('GET' if data is None else 'PUT',url,data=data,timeout=(12,150),stream=True,allow_redirects=False) as r:
                if r.status_code not in (200,201,204):raise IOError('status')
                if file:
                    h=hashlib.sha256()
                    with file.open('wb') as out:
                        for b in r.iter_content(2097152):out.write(b);h.update(b)
                    assert h.hexdigest()==digest
                    return
                b=r.content
                if digest:assert sha(b)==digest
                return b
        except Exception:
            if j==4:raise IOError('object transport') from None
            time.sleep(2**j)
def save(k,b):
    put,get=job['out'][k]
    xfer(put,data=b)
    assert xfer(get,digest=sha(b))==b
    return dict(sha256=sha(b),bytes=len(b))
def state(phase,**more):
    report.update(stage=phase,elapsed=round(time.monotonic()-tic,2),**more)
    print(phase,report['elapsed'],flush=True)
    xfer(job['state'],data=dump(report))
def grab(item):
    k,rec=item
    p=root/'src'/k
    p.parent.mkdir(exist_ok=True,parents=True)
    xfer(job['links'][k],digest=rec['sha256'],file=p)
    assert p.stat().st_size==rec['bytes']
def runstep(key,args,cwd,env,watch=False,input_bytes=None):
    start=time.monotonic()
    with tempfile.TemporaryFile() as f:
        with sp.Popen(args,cwd=cwd,env=env,stdout=f,stderr=sp.STDOUT,stdin=sp.PIPE if input_bytes else sp.DEVNULL) as p:
            if input_bytes:p.stdin.write(input_bytes);p.stdin.close()
            while p.poll() is None:
                try:p.wait(12)
                except sp.TimeoutExpired:
                    if watch and (root/'data/snapshot.json').is_file():
                        try:state(key,measurement=json.loads((root/'data/snapshot.json').read_bytes()))
                        except IOError:pass
            report['timings'][key]=round(time.monotonic()-start,3)
            if p.returncode:
                f.seek(0)
                log=f.read().decode(errors='replace').splitlines()
                report['process_error']=dict(step=key,code=p.returncode,trace=[l[-240:] for l in log[-14:] if 'http' not in l and 'X-Amz' not in l and len(l)<460])
                raise RuntimeError(key)
def do_pack(py=sys.executable,env=None):
    modules,e=job['private_pack']
    p=root/'trusted';p.mkdir(mode=0o700)
    for k,v in modules.items():(p/k).write_text(v)
    # Use the separate, preinstalled CPU Python supplied by the GPU image.
    code="import json,sys,pack14;pack14.main(json.load(sys.stdin))"
    runstep('pack',[py,'-c',code],p,dict(env if env else os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),input_bytes=dump(e))
    status=json.loads(xfer(e['out']['report'][1]))
    assert status['verified'] and status['freeze']==e['freeze']
    return status['packets']
def execute():
    gpu=sp.check_output(['nvidia-smi','--query-gpu=name,compute_cap,driver_version','--format=csv,noheader'],text=True).strip()
    assert ', 8.9,' in gpu and len(gpu.splitlines())==1
    state('boot',gpu=gpu)
    for k,v in job['files'].items():
        assert Path(k).name==k
        (root/k).write_text(v)
    manifest=json.loads((root/'artifacts.json').read_bytes())
    work=root/'work'
    data=root/'data';data.mkdir()
    prj=work/'ProjFusion'
    with ThreadPoolExecutor(9) as pool:
        pack=None
        if job.get('private_pack') and sp.call([sys.executable,'-c','import numpy, scipy, PIL, requests'])==0:
            pack=pool.submit(do_pack)
        entries=list(manifest['objects'].items())+[('runtime.tar.gz',job['runtime'])]
        list(pool.map(grab,entries))
        state('assets',assets=len(entries))
        runstep('prepare',[sys.executable,root/'prepare_offline.py',root/'src',work],root,os.environ.copy())
        py=work/'runtime/python/bin/python3'
        p2=work/'pointnet2/pointnet2_ops_lib'
        env=dict(HOME=str(work),TORCH_HOME=str(work/'torch'),CUDA_HOME='/usr/local/cuda-11.8',
            PATH=f'{py.parent}:/usr/local/cuda-11.8/bin:/usr/bin:/bin',PYTHONNOUSERSITE='1',PIP_NO_INDEX='1',
            PIP_NO_CACHE_DIR='1',PIP_DISABLE_PIP_VERSION_CHECK='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
            MAX_JOBS='5',TORCH_CUDA_ARCH_LIST='8.9',CXXFLAGS='-g0',CFLAGS='-g0',
            LD_LIBRARY_PATH='/usr/local/cuda-11.8/lib64:'+os.environ.get('LD_LIBRARY_PATH',''),
            TORCH_EXTENSIONS_DIR=str(work/'extensions'),PYTHONUNBUFFERED='1',CUDA_VISIBLE_DEVICES='0')
        state('install')
        runstep('pip',[py,'-m','pip','install','--no-index','--no-compile','--find-links',work/'wheels','-r',root/'requirements-target.txt','knn-cuda==0.2+pf619617b'],prj,env)
        runstep('check',[py,'-m','pip','check'],prj,env)
        runstep('plugins',[py,root/'restore_runtime.py',root/'src/runtime.tar.gz',work],prj,env)
        env['PYTHONPATH']=os.pathsep.join(map(str,(p2,prj,prj/'models/pointgpt/chamfer_dist')))
        for f in job['modules']:(prj/f).write_text(job['files'][f])
        if job.get('private_pack') and not pack:pack=pool.submit(do_pack,py,env)
        state('smoke')
        runstep('smoke',[py,'check_gpu.py'],prj,env)
        state('input',smoke=json.loads((prj/'smoke.json').read_bytes()))
        records=pack.result() if pack else job['packets']
        assert len(records)==2 and all(39<=v['frames']<=41 and v['jobs']==264 for v in records)
        state('real_data',input_sha256=[v['sha256'] for v in records])
        for i,r in enumerate(records):xfer(job['input'][i],digest=r['sha256'],file=data/('input%d'%i))
    t=time.monotonic()
    runstep('pressure',[py,'stress.py',data,json.dumps([r['frames'] for r in records])],prj,env,watch=True)
    snapshot=json.loads((data/'snapshot.json').read_bytes())
    assert snapshot['stage']=='bench_complete'
    state('save',measurement=snapshot)
    def submit(i):
        name='rows%d.gz'%i
        receipt=json.loads((data/('receipt%d'%i)).read_bytes())
        b=(data/name).read_bytes()
        assert sha(b)==receipt['output_sha256'] and len(receipt['trajectories'])==264
        raw=save(name,b)
        # Reopen from private storage in a second request. Check every trajectory.
        stored=xfer(job['out'][name][1],digest=receipt['output_sha256'])
        hashes={k:hashlib.sha256() for k in receipt['trajectories']}
        counts=dict.fromkeys(hashes,0)
        for line in gzip.decompress(stored).splitlines(keepends=True):
            if line[:1]!=b'[':continue
            k=line[2:66].decode()
            hashes[k].update(line);counts[k]+=1
        assert set(counts.values())=={records[i]['frames']}
        assert {k:h.hexdigest() for k,h in hashes.items()}==receipt['trajectories']
        receipt.update(input_sha256=records[i]['sha256'],freeze=job['freeze'],reopened=True)
        return dict(data=raw,receipt=save('receipt%d'%i,dump(receipt)))
    with ThreadPoolExecutor(2) as pool:report['outputs']=list(pool.map(submit,range(2)))
    report['telemetry']=save('telemetry',(data/'telemetry').read_bytes())
    state('verified',readback=True,including_smoke_and_storage_s=time.monotonic()-t)
def main(j):
    global job,report,tic
    job=j;tic=time.monotonic()
    report=dict(freeze=j['freeze'],timings={})
    root.mkdir(mode=0o700,exist_ok=False)
    try:execute()
    except BaseException as e:
        report.update(stage='error',kind=type(e).__name__,where=[[Path(x.filename).name,x.lineno] for x in traceback.extract_tb(e.__traceback__)[-7:]])
    report['elapsed']=time.monotonic()-tic
    save('done',dump(report))
    print('receipt',report['stage'],flush=True)
