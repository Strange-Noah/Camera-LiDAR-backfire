"""Single lease. One POST. Control-host readback. No retained credentials."""
from cloud import *
from guard import ident,release,lookup,revoke
import subprocess,shlex,zlib,tempfile,base64,shutil,traceback,plistlib
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(HERE/'src/screen'))
import plan,stage,freeze,readback
encode=enc
st=iso
REG=plan.REG
IMAGE='python:3.12-bookworm'
DATA=['tasks/'+t['id']+'.json.gz' for t in plan.tasks()]
OUT=DATA+['phases/'+k+'.json'for k in ('boot','synthetic','parity','isolated','readback')]+['done.json','private-log.json','bench.json','tests.json','admission.json','parity.json','settings.json','environment.txt','summary.json']
INPUT=['tracks.json','raw-source.json','raw.json','verified-inputs.json','cal-source.json','cal.json','directions.json','v1_response_scales.json','oracle_design.json']
def event(key,**detail):
    d=dict(at=time.time(),event=key,**detail)
    with (HERE/'log.jsonl').open('ab') as f:f.write(encode(d)+b'\n')
    print(st(),key,detail,flush=True)
def atomic(k,b):
    p=HERE/k;t=p.with_suffix('.new')
    t.write_bytes(b);os.replace(t,p)
def signature(key,ttl,write=False):
    assert key.startswith(P) or (not write and key.startswith(BASE+'temporary/'+TAG+'-'))
    assert 1<=ttl<=15550
    params=dict(Bucket=B,Key=key)
    if write:params['IfNoneMatch']='*'
    return s.generate_presigned_url('put_object' if write else 'get_object',Params=params,ExpiresIn=ttl)
def source():
 freeze.verify()
 src={p.relative_to(HERE/'src').as_posix():p.read_text()for p in (HERE/'src').rglob('*') if p.is_file()and p.suffix in ('.py','.txt','.json')}
 assert len(src)==len(freeze.inventory()['files'])+1
 mf={k:meta(v.encode())for k,v in src.items()}
 ops={k:(HERE/k).read_text() for k in ('boot.py','guard.py','driver.py','cloud.py','node.py','features.py','parity.py','dispatch.py','taskrun.py','rawbind.py','calbind.py','bind.py','hist.py','discover.py','lookup_assets.py','more.py','validate_inputs.py')}
 for k,v in {**src,**ops}.items():
  if k.endswith('.py'):compile(v,k,'exec')
 code=enc(dict(source=src,ops=ops,manifest=mf))
 assert json.loads(zlib.decompress(zlib.compress(code)))['source']==src
 return mf,src,ops,code
def preflight():
 mf,src,ops,code=source()
 inv=inventory()
 assert all(k.startswith(('prior/','binding/'))or k in ('source.json','spec.json') for k in inv)and not (HERE/'lease.json').exists()
 assert not any(x['name'].startswith('sgr-screen01') for x in pods())
 x,=[x for x in api('catalog/cpus?include=AVAILABILITY&product=POD&vcpuCount=2')['cpus']if x['id']=='cpu3g']
 assert x.get('availability')in ('HIGH','MEDIUM','LOW') and x['price']['securePerVcpu']<=.04 and x['vcpu']['min']<=2
 assert api('billing/balance')['balanceAmount']>=.40
 inputs={k:meta((HERE/k).read_bytes())for k in INPUT}
 assert json.loads((HERE/'verified-inputs.json').read_bytes())['tracks']==inputs['tracks.json']
 spec=dict(revision=REV,name=TAG,cpu='cpu3g',vcpu=2,ram=8,disk=8,cloud='SECURE',image=IMAGE,threads=1,
  nominal_hourly_usd=x['price']['securePerVcpu']*2,limits_s=dict(case=15120,exit=15510,stop=15550,release=15555,total=16200),
  disk_usd_hr=8*.10/730,registration=REG,plan=plan.sha(plan.enc(plan.make())),inputs=inputs,code=meta(code),sources=mf,
  operations={k:meta(v.encode()) for k,v in ops.items()},outputs=OUT,scope='Train-inner 72..83. Clock 72,83. No Validation or Test.')
 assert (spec['nominal_hourly_usd']+spec['disk_usd_hr'])*4.5<.40
 return spec,src,ops,code
def dry():
 import io,contextlib
 spec,*_=preflight()
 reg=stage.get_reg(s);r=json.loads((HERE/'raw.json').read_bytes())
 class Mock:
  def generate_presigned_url(self,method,Params,ExpiresIn):
   assert method=='get_object' and Params['Bucket']==B and 0<ExpiresIn<=15120
   return 'https://test.invalid/'
 gs=[stage.grant(Mock(),reg,i,int(time.time())+15120,r.get(str(i)))for i in plan.TRACKS]
 assert sum(len(g['objects'])for g in gs)==1052
 assert len(DATA)==len(set(DATA))==38
 stmp=HERE/'src/screen/launch.py'
 code=stmp.read_text()
 assert code.count('worker failed')==1 and code.count("run([a for a in tasks() if a['kind']=='fixed']")==1
 # Scope, rejected stopAt, atomic lease, no duplicate write, no executable cloud action.
 t=int(time.time());lease=dict(t0=t,name=TAG)
 dummy=dict(id='dry-run',name=TAG,createdAt=iso(t),stopAt=iso(t+15550),cpu=True)
 ident(dummy,lease)
 for k,v in [('name','different'),('stopAt',iso(t+15551)),('gpu',True)]:
  try:ident({**dummy,k:v},lease)
  except AssertionError:pass
  else:raise ValueError('isolation')
 with tempfile.TemporaryDirectory(dir=HERE)as tmp:
  p=Path(tmp);h=sha(b'first');fp=p/'example.json.gz';fp.write_bytes(b'first')
  assert sha(fp.read_bytes())==h and sha(b'second')!=h and 'restore accepted file' in code
  c=subprocess.run([sys.executable,'-c','raise SystemExit(9)']);assert c.returncode==9
 plist=dict(Label='org.ocamo.sgrscreen01.once',ProgramArguments=[sys.executable,str(HERE/'guard.py')],WorkingDirectory=str(HERE),RunAtLoad=True,KeepAlive=False,ProcessType='Background',EnvironmentVariables={k:os.environ[k] for k in ('HOME','PATH','PYTHONPATH','OCAMO_ENDPOINT','PYTHONNOUSERSITE','PYTHONDONTWRITEBYTECODE')},StandardOutPath=str(HERE/'guard.log'),StandardErrorPath=str(HERE/'guard.err'))
 atomic('guard.plist',plistlib.dumps(plist))
 print('dry',len(gs),len(DATA),spec['plan'],spec['inputs']['cal.json']['sha256'])
def request(spec,src,ops,code):
 assert (HERE/'armed').is_file() and not (HERE/'lease.json').exists()
 os.kill(int((HERE/'armed').read_text()),0)
 with ThreadPoolExecutor(4)as pool:list(pool.map(lambda k:put(P+'binding/'+k,(HERE/k).read_bytes()),INPUT))
 put(P+'source.json',code);put(P+'spec.json',encode(spec))
 t=int(time.time());lease=dict(t0=t,name=TAG,freeze=sha(encode(spec)))
 atomic('lease.json',encode(lease));event('t0',epoch=t)
 for _ in range(30):
  if (HERE/'ack').exists():break
  time.sleep(.25)
 assert int((HERE/'ack').read_text())==t
 put(P+'lease.json',encode(lease))
 with tempfile.TemporaryDirectory(dir=HERE)as tmp:
  path=Path(tmp)/'grants'
  h=subprocess.check_output([sys.executable,'stage.py',str(path),str(t+15120),'--raw',str(HERE/'raw.json')],cwd=HERE/'src/screen',timeout=90,stderr=subprocess.DEVNULL).decode().strip()
  assert sha((path/'index.json').read_bytes())==h
  grants={f.name:f.read_text()for f in path.iterdir()}
  assert len(grants)==14 and all(f.stat().st_mode&0o777==0o600 for f in path.iterdir())
  for i in plan.TRACKS:
   g=json.loads(grants[str(i)+'.json']);assert g['registration']==REG and g['expiry']==t+15120 and len(g['objects'])==(121 if i in plan.CLOCK_TRACKS else 81)
   for k,v in g['objects'].items():
    assert v['url'].startswith('https://') and ('Range'not in v['headers']or 'range'in v['url'].lower())
  job=dict(t0=t,signed_at=time.time(),freeze=lease['freeze'],hashes=spec['sources'],source=src,worker=ops['node.py'],cal=(HERE/'cal.json').read_text(),cal_sha=spec['inputs']['cal.json']['sha256'],grants=grants,index=h,out={k:[signature(P+k,int(t+15500-time.time()),w) for w in (True,False)] for k in OUT})
  job.update({k:ops[k] for k in ['parity.py','features.py','dispatch.py','taskrun.py']})
  packed=zlib.compress(encode(job),9)
  assert json.loads(zlib.decompress(packed))==job
  digest=sha(packed);key=BASE+'temporary/'+TAG+'-'+digest[:18]
  atomic('tmpref',encode(dict(key=key,h=digest)))
  put(key,packed)
 event('grant_ready',count=1052,expires=t+15120)
 assert time.time()<t+120 and not any(p['name']==TAG for p in pods())
 script='left=$(('+str(t+15510)+'-$(date +%s))); test "$left" -gt 0 || exit 2; exec timeout -k 5s "$left" python3 -u -c '+shlex.quote(ops['boot.py'])
 body=dict(name=TAG,image=IMAGE,cloud='SECURE',cpu=dict(id='cpu3g',vcpuCount=2),disk=8,ports=[],startSsh=False,startJupyter=False,
     entrypoint=['/bin/bash','-c'],cmd=[script],env=dict(SGR_JOB=signature(key,640),SGR_DIGEST=digest),
     restarts=dict(policy='NEVER',terminateOnExit=True),stopAt=st(t+15550))
 event('post')
 try:
     p=api('pods',body,timeout=30)
 except Exception as e:
     event('post_exception',kind=type(e).__name__,code=getattr(e,'code',None))
     for _ in range(5):
         time.sleep(5)
         matches=[p for p in pods() if p['name']==TAG]
         if matches:break
     if not matches:raise
     p,=matches
 ident(p,lease)
 atomic('pod.id',p['id'].encode())
 private={k:p.get(k) for k in ('id','name','cpu','cloud','cost','disk','createdAt','startedAt','stopAt','restarts','mounts','status','image')}
 atomic('created.json',encode(private))
 event('created',cost=p['cost'],vcpu=p['cpu']['vcpuCount'],memory=p['cpu']['memory'],stop_at=p['stopAt'])
 assert p['cpu']['id']=='cpu3g' and p['cpu']['vcpuCount']==2 and p['cost']<=.08 and p['restarts']['terminateOnExit'] and p['restarts']['policy']=='NEVER'
 put(P+'created.json',encode(private))
 return lease,p['id']
def independent(done):
    assert done['stage']=='complete' and done['verified'] and done['grant_deleted']
    assert done['freeze']==json.loads((HERE/'lease.json').read_bytes())['freeze']
    def one(k):
        b=get(P+k,done['objects'][k]['sha256']);assert meta(b)==done['objects'][k]
        return k,b
    with ThreadPoolExecutor(5)as pool:blobs=dict(pool.map(one,done['objects']))
    with tempfile.TemporaryDirectory(dir=HERE)as wd:
        for k in DATA:
            if k in blobs:(Path(wd)/Path(k).name).write_bytes(blobs[k])
        q=readback.summarize(Path(wd),json.loads(blobs['settings.json'])['cal_sha'])
        assert q==json.loads(blobs['summary.json'])
    receipt=encode(dict(checked_at=time.time(),done=meta(get(P+'done.json')),files=q['files'],missing=q['missing'],summary=meta(blobs['summary.json']),objects=done['objects']))
    atomic('readback.json',receipt)
    put(P+'host-readback.json',receipt)
    event('independent',files=len(q['files']),missing=q['missing'])
def monitor(lease,pid):
    t=lease['t0'];last='';missing=0;erased=False;checked=set()
    while time.time()<t+15535:
        try:
            inv=inventory()
            if 'done.json'in inv:
                done=json.loads(get(P+'done.json'))
                event('receipt',stage=done['stage'],wall_s=round(done['end']-done['start'],3))
                return
            if 'phases/boot.json'in inv:
                if not erased:revoke(**json.loads((HERE/'tmpref').read_bytes()));erased=True;event('grant_bundle_removed')
                phase=next(k for k in ('readback','isolated','parity','synthetic','boot')if 'phases/'+k+'.json'in inv)
                for k in DATA:
                    if k not in inv or k in checked:continue
                    with tempfile.TemporaryDirectory(dir=HERE) as wd:
                        fp=Path(wd)/Path(k).name
                        fp.write_bytes(get(P+k))
                        q,h=readback.read(fp,plan.tasks()[DATA.index(k)],json.loads(get(P+'settings.json'))['cal_sha'])
                        put(P+'verified/'+fp.name+'.json',enc(dict(task=q['task']['id'],sha256=h,bytes=inv[k],input=q['input_sha'])))
                        checked.add(k)
                state=(phase,len(checked))
                if state!=last:event('progress',phase=phase,files=len(checked));last=state
            p=lookup(pid)
            missing=missing+1 if p is None else 0
            if missing>=3 or p is not None and p['status'] in ('ERROR','EXITED'):return
        except Exception as e:event('transport',error=type(e).__name__)
        time.sleep(16 if checked else 6)
def close(lease,pid):
    t=lease['t0']
    while time.time()<t+16190:
        try:
            if release(lease,pid):
                at=time.time()
                revoke(**json.loads((HERE/'tmpref').read_bytes()))
                rc=dict(t0=t,absent_at=at,seconds_to_absence=at-t,checked_at=time.time(),by_id=404,absent_by_id_and_name=True,
                        mounts=0,grant_bundle_absent=True,grant_expiry=t+15500,no_repeat=True,scheduled=False)
                atomic('released.json',encode(rc))
                event('released',seconds=round(at-t,3),http=404)
                if 'released.json' not in inventory():put(P+'released.json',encode(rc))
                return
        except Exception as e:event('release_check',kind=type(e).__name__)
        time.sleep(4)
    raise RuntimeError('manual release required')
def main():
    os.umask(0o077)
    assert __debug__
    if sys.argv[1:]==['dry']:return dry()
    args=preflight()
    event('preflight',sha=sha(encode(args[0])))
    if sys.argv[1:]!=['run']:return
    try:
        lease,pid=request(*args)
        monitor(lease,pid)
    finally:
        if (HERE/'pod.id').exists():
            close(json.loads((HERE/'lease.json').read_bytes()),(HERE/'pod.id').read_text())
        elif (HERE/'tmpref').exists() and not any(x['name']==TAG for x in pods()):
            revoke(**json.loads((HERE/'tmpref').read_bytes()))
    independent(json.loads(get(P+'done.json')))
    if not (HERE/'readback.json').is_file():raise RuntimeError('inspect partial results, no retry')
if __name__=='__main__':
    try:main()
    except BaseException as e:
        event('error',kind=type(e).__name__,where=[(Path(t.filename).name,t.lineno) for t in traceback.extract_tb(e.__traceback__)[-6:]])
        sys.exit(1)
