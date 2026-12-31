"""One-shot worker. No provider, R2 or GitHub account credentials."""
from pathlib import Path
import os,json,time,hashlib,subprocess as sp,sys,shutil,base64,urllib.request as u,resource,re,traceback,platform
def enc(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
root=Path.cwd()
work=root/'selection-v1'
private=root/'private'
stop=job['t0']+1320
started=time.time()
report=dict(start=started,r2_clock_diff_s=job['clock_skew_s'],t0=job['t0'],freeze=job['freeze'],steps={},objects={},python=platform.python_version(),stage='boot')
def transfer(k,b=None):
    for attempt in range(3):
        try:
            url=job['out'][k][int(b is None)]
            req=u.Request(url,data=b,method='GET' if b is None else 'PUT')
            if b is not None and k!='state.json':req.add_header('If-None-Match','*')
            with u.urlopen(req,timeout=12) as res:
                assert res.status in (200,201,204)
                return res.read()
        except Exception as ex:
            if getattr(ex,'code',None)==412 and b is not None and transfer(k)==b:return b''
            if attempt==2:raise RuntimeError('transport '+k) from None
            time.sleep(1+attempt)
def store(k,b):
    if k in report['objects']:assert report['objects'][k]['sha256']==sha(b);return
    transfer(k,b)
    assert transfer(k)==b
    report['objects'][k]=dict(bytes=len(b),sha256=sha(b))
def phase(label):
    report['stage']=label
    report['updated']=time.time()
    transfer('state.json',enc(report))
def checkpoint():
    for p in sorted((private/'real').glob('*.json')):
        k='real/'+p.name
        if k in job['out'] and k not in report['objects']:store(k,p.read_bytes())
def safe(b):
    s=b.decode(errors='replace')
    return '\n'.join(l for l in s.splitlines() if not any(x in l.lower() for x in ('http','signature','x-amz','authorization','sgr_job','grant','secret','token','apikey','access_key')))[:48000]
logs={}
def run(key,cmd,*,env=None,real=False):
    global logs
    left=int(stop-time.time())
    assert 0<left<=1320
    limit=left if real else min(left,360)
    command=['timeout','--signal=TERM','--kill-after=5s',str(limit),*map(str,cmd)]
    with (private/(key+'.log')).open('wb') as log:
        start=time.time()
        p=sp.Popen(command,cwd=work,stdout=log,stderr=sp.STDOUT,env=env,stdin=sp.DEVNULL)
        while True:
            pid,sts,usage=os.wait4(p.pid,os.WNOHANG)
            if pid:break
            if real:
                try:checkpoint()
                except RuntimeError:pass
            time.sleep(.08)
        p.returncode=os.waitstatus_to_exitcode(sts)
    finish=time.time()
    stat=dict(start=start,end=finish,wall_s=finish-start,user_s=usage.ru_utime,system_s=usage.ru_stime,
              maxrss_kib=usage.ru_maxrss,code=p.returncode)
    report['steps'][key]=stat
    data=(private/(key+'.log')).read_bytes()
    logs[key]=safe(data)
    if real:checkpoint()
    if p.returncode:raise RuntimeError('failed '+key)
    return data
def main():
    private.mkdir(mode=0o700)
    work.mkdir(mode=0o700)
    assert sys.version_info[:2]==(3,12) and 0<=time.time()-job['t0']<1320
    report['seconds_since_package']=time.time()-float(job['signed_at'])
    assert -3<=report['seconds_since_package']<1320
    report['allowed_cpus']=len(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','BLAS_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','RAYON_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
        os.environ[k]='1'
    os.environ.update(PIP_NO_CACHE_DIR='1',PIP_DISABLE_PIP_VERSION_CHECK='1',PYTHONNOUSERSITE='1')
    phase('boot')
    for k,v in job['source'].items():
        b=v.encode()
        assert not Path(k).is_absolute() and '..' not in Path(k).parts and sha(b)==job['hashes'][k]['sha256']
        p=work/k;p.parent.mkdir(exist_ok=True);p.write_bytes(b)
    assert len(job['source'])==len(job['hashes'])
    grant=private/'pilot.grant'
    raw=job.pop('grant').encode()
    assert sha(raw)==job['grant_digest']
    grant.write_bytes(raw)
    del raw
    report['grant_checked']=True
    phase('install')
    run('venv',[sys.executable,'-m','venv',root/'env'])
    py=root/'env/bin/python'
    pip=[py,'-m','pip']
    run('pip',pip+['install','--only-binary=:all:','--retries','2','--timeout','25','setuptools==80.9.0','-r','pilot/requirements.txt'])
    run('pip_check',pip+['check'])
    frozen=run('freeze',pip+['freeze','--all'])
    assert b'://' not in frozen
    store('environment.txt',frozen)
    run('compile',[py,'-m','compileall','-q','pilot','check_design.py','original.py'])
    phase('synthetic')
    path=private/'synthetic'
    run('synthetic',[py,'pilot/run.py','--synthetic','--out',path])
    a=json.loads(run('synthetic_readback',[py,'pilot/readback.py',path,'synthetic']))
    b=json.loads(run('tests',[py,'pilot/tests.py',path]))
    ref=json.loads((work/'pilot/selfcheck.json').read_bytes())
    assert b==ref['tests']
    assert all(v==a[k] for k,v in ref['verified_runs'][0].items() if k!='digest')
    assert json.loads((path/'start.json').read_bytes())['source_sha256']==ref['code']
    report.update(synthetic=a,tests=b)
    store('synthetic.json',enc({p.name:json.loads(p.read_bytes()) for p in path.glob('*.json')}))
    phase('real')
    probe=root/'instrument';probe.mkdir()
    (probe/'sitecustomize.py').write_text(job['monitor'])
    timing=private/'timings.json'
    env=dict(os.environ,PYTHONPATH=str(probe),SGR_TIMES=str(timing))
    assert 0<stop-time.time()<=1320
    path=private/'real'
    run('real',[py,'pilot/run.py','--grant',grant,'--digest',job['grant_digest'],'--stop-at',stop,'--out',path],real=True,env=env)
    grant.unlink(missing_ok=True)
    phase('readback')
    a=json.loads(run('real_readback',[py,'pilot/readback.py',path,'train_inner_72_first_six']))
    report['real']=a
    if timing.is_file():store('timings.json',timing.read_bytes())
    report['verified']=True
try:
    main()
except BaseException as e:
    report['error']=dict(kind=type(e).__name__,where=[[Path(x.filename).name,x.lineno] for x in traceback.extract_tb(e.__traceback__)[-6:]])
finally:
    (private/'pilot.grant').unlink(missing_ok=True)
    report['grant_deleted']=True
    checkpoint()
    store('private-log.json',enc(logs))
    report['end']=time.time()
    phase('complete' if report.get('verified') else 'error')
    raw=enc(report)
    transfer('done.json',raw)
    assert transfer('done.json')==raw
