"""One-shot worker. No provider, R2 or GitHub account credentials."""
from pathlib import Path
import os,json,time,hashlib,subprocess as sp,sys,shutil,base64,urllib.request as u,resource,re,traceback,platform
def enc(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
root=Path.cwd()
work=root/'selection-v1'
private=root/'private'
stop=job['t0']+15120
started=time.time()
report=dict(start=started,r2_clock_diff_s=job['clock_skew_s'],t0=job['t0'],freeze=job['freeze'],steps={},objects={},python=platform.python_version(),stage='boot')
def transfer(k,b=None):
    for attempt in range(3):
        try:
            url=job['out'][k][int(b is None)]
            req=u.Request(url,data=b,method='GET' if b is None else 'PUT')
            if b is not None:req.add_header('If-None-Match','*')
            with u.urlopen(req,timeout=35) as res:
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
    store('phases/'+label+'.json',enc(report))
def net():
 v=[list(map(int,r.split(':')[1].split())) for r in Path('/proc/net/dev').read_text().splitlines() if ':' in r and not r.strip().startswith('lo:')]
 return [sum(r[i]for r in v)for i in [0,8]]
def checkpoint():
 for p in sorted((private/'results').glob('*.json.gz')):
  key='tasks/'+p.name
  if key in report['objects']:continue
  assert key in job['out']
  store(key,p.read_bytes())
  report.setdefault('synced',{})[key]=time.time()
def safe(b):
 s=b.decode(errors='replace')
 return '\n'.join(l for l in s.splitlines() if not any(x in l.lower() for x in ('http','signature','x-amz','authorization','sgr_job','grant','secret','token','apikey','access_key')))[:48000]
logs={}
screen=work/'screen'
def run(key,cmd,real=False):
 left=int(stop-time.time()) if key!='readback' else int(stop+280-time.time())
 assert 0<left<=15400
 limit=left if real else min(left,540)
 command=['timeout','--signal=TERM','--kill-after=5s',str(limit),*map(str,cmd)]
 start=time.time()
 n=net()
 with (private/(key+'.log')).open('wb') as log,(private/(key+'.err')).open('wb') as err:
  p=sp.Popen(command,cwd=screen,stdout=log,stderr=err,stdin=sp.DEVNULL)
  while True:
   pid,sts,usage=os.wait4(p.pid,os.WNOHANG)
   if pid:break
   if real and (private/'timing-ended').is_file():
    try:checkpoint()
    except RuntimeError:pass
   time.sleep(1 if real else .12)
  p.returncode=os.waitstatus_to_exitcode(sts)
 end=time.time()
 report['steps'][key]=dict(start=start,end=end,wall_s=end-start,user_s=usage.ru_utime,system_s=usage.ru_stime,
  maxrss_kib=usage.ru_maxrss,code=p.returncode,network=[x-y for x,y in zip(net(),n)])
 data=(private/(key+'.log')).read_bytes()
 logs[key]=dict(out=safe(data),err=safe((private/(key+'.err')).read_bytes()))
 if real:checkpoint()
 if p.returncode and not real:raise RuntimeError('failed '+key)
 return data
def main():
 private.mkdir(mode=0o700)
 work.mkdir(mode=0o700)
 assert sys.version_info[:2]==(3,12) and 0<=time.time()-job['t0']<15120
 report['seconds_since_package']=time.time()-float(job['signed_at'])
 assert -3<=report['seconds_since_package']<15120
 report['allowed_cpus']=sorted(os.sched_getaffinity(0))
 report['kernel']=platform.release()
 report['processor']=next((s.split(':')[-1].strip()for s in Path('/proc/cpuinfo').read_text().splitlines()if 'model name'in s),'unknown')
 for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','BLAS_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','RAYON_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
  os.environ[k]='1'
 for path,text in job['source'].items():
  fp=work/path;assert fp.resolve().is_relative_to(work) and sha(text.encode())==job['hashes'][path]['sha256']
  fp.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
  fp.write_text(text)
 grants=private/'grants';grants.mkdir(mode=0o700)
 for name,text in job.pop('grants').items():
  assert Path(name).name==name
  (grants/name).write_text(text)
 assert sha((grants/'index.json').read_bytes())==job['index']
 cal=private/'cal.json';cal.write_text(job['cal']);assert sha(cal.read_bytes())==job['cal_sha']
 for key in ('parity.py','dispatch.py','features.py','taskrun.py'):(root/key).write_text(job[key])
 os.environ['PYTHONPATH']=str(root)
 phase('boot')
 run('venv',[sys.executable,'-m','venv',root/'env'])
 py=root/'env/bin/python'
 pip=[py,'-m','pip']
 run('pip',pip+['install','--only-binary=:all:','--retries','2','--timeout','25','setuptools==80.9.0','-r','../pilot/requirements.txt'])
 run('pip_check',pip+['check'])
 frozen=run('freeze',pip+['freeze','--all'])
 assert b'://' not in frozen
 store('environment.txt',frozen)
 run('source',[py,'freeze.py','--check'])
 phase('synthetic')
 for key in ['bench','tests']:
  b=run(key,[py,key+'.py'])
  json.loads(b);store(key+'.json',b)
 settings=private/'settings.json';receipt=private/'admission.json'
 opts=['--settings',settings,'--t0',job['t0'],'--grants',grants,'--index',job['index'],'--cache',private/'cache','--out',private/'results']
 calopts=['--cal',cal,'--cal-sha',job['cal_sha']]
 run('bind',[py,'freeze.py',*opts,*calopts,'--clock',72,83])
 phase('parity')
 b=run('parity',[py,root/'parity.py',settings]);pairs=json.loads(b)
 store('parity.json',b)
 report['aligned']=all(q['aligned'] for x in pairs.values()for q in x['probes'].values())
 if not report['aligned']:
  settings.rename(private/'full.json')
  run('partial',[py,'freeze.py',*opts,'--partial','--clock',72,83])
 store('settings.json',settings.read_bytes())
 a=run('admission',[py,'admission.py',settings])
 receipt.write_bytes(a);store('admission.json',a)
 report['slots']=json.loads(a)['jobs']
 phase('isolated')
 run('launch',[py,root/'dispatch.py',settings,receipt],True)
 shutil.rmtree(grants)
 phase('readback')
 summary=private/'summary.json'
 run('readback',[py,'readback.py',private/'results',summary,*(['--cal-sha',job['cal_sha']] if report['aligned']else [])])
 store('summary.json',summary.read_bytes())
 result=json.loads(summary.read_bytes())
 assert all(report['objects']['tasks/'+k+'.json.gz']['sha256']==v for k,v in result['files'].items())
 report['missing']=result['missing']
 report['verified']=True
try:
 main()
except BaseException as e:
 report['error']=dict(kind=type(e).__name__,where=[[Path(x.filename).name,x.lineno] for x in traceback.extract_tb(e.__traceback__)[-6:]])
finally:
 if (private/'grants').exists():shutil.rmtree(private/'grants')
 report['grant_deleted']=not (private/'grants').exists()
 checkpoint()
 store('private-log.json',enc(logs))
 report['end']=time.time()
 report['network']=net()
 for k in ['memory.peak','cpu.stat','cpu.max','memory.max']:
  f=Path('/sys/fs/cgroup')/k
  if f.is_file():report[k]=f.read_text().strip()
 report['stage']='complete' if report.get('verified') else 'error'
 raw=enc(report);transfer('done.json',raw)
 assert transfer('done.json')==raw
 shutil.rmtree(private)
