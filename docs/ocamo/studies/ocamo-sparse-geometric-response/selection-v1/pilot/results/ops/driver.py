"""Original OExCa host, one frozen pilot only. Uses controller-local private files."""
from control import *
from guard import ident,release,lookup,revoke
import subprocess,shlex,zlib,tempfile,base64,shutil,traceback
from urllib.parse import urlencode
from concurrent.futures import ThreadPoolExecutor
from readback import verify
IMAGE='python:3.12-bookworm'
DATA=['real/'+n+'.json' for n in ['start',*['blind%d'%i for i in range(6)],'offline','complete']]
OUT=DATA+['state.json','done.json','private-log.json','synthetic.json','timings.json','environment.txt']
def event(key,**detail):
    d=dict(at=time.time(),event=key,**detail)
    with (HERE/'log.jsonl').open('ab') as f:f.write(encode(d)+b'\n')
    print(st(),key,detail,flush=True)
def atomic(k,b):
    p=HERE/k;t=p.with_suffix('.new')
    t.write_bytes(b);os.replace(t,p)
def signature(key,ttl,write=False):
    assert key.startswith(P) or (not write and key.startswith(BASE+'temporary/'+TAG+'-'))
    assert 1<=ttl<=1500
    params=dict(Bucket=B,Key=key)
    if write and not key.endswith('/state.json'):params['IfNoneMatch']='*'
    return s.generate_presigned_url('put_object' if write else 'get_object',Params=params,ExpiresIn=ttl)
def source():
    mf=json.loads((HERE/'manifest.json').read_bytes())
    src={k:(HERE/'src'/k).read_text() for k in mf}
    expected=json.loads(src['pilot/selfcheck.json'])['code']
    for k,v in src.items():
        assert sha(v.encode())==mf[k]['sha256']
        if Path(k).name in expected:assert sha(v.encode())==expected[Path(k).name]
        if k.endswith('.py'):compile(v,k,'exec')
    ops={k:(HERE/k).read_text() for k in ('boot.py','worker.py','sitecustomize.py','guard.py','driver.py','control.py')}
    for k,v in ops.items():compile(v,k,'exec')
    code=encode(dict(source=src,ops=ops,manifest=mf))
    assert json.loads(zlib.decompress(zlib.compress(code)))['source']==src
    return mf,src,ops,code
def preflight():
    mf,src,ops,code=source()
    refs,cfg=registration()
    identities=json.loads((HERE/'input-hashes.json').read_bytes())
    assert {k:{v:refs[k][v] for v in ('bytes','sha256')} for k in NEEDED}==identities
    assert not inventory() and not (HERE/'lease.json').exists()
    assert not any(x['name'].startswith('sgr-v1-72') for x in pods())
    x,=[x for x in catalog() if x['id']=='cpu3g']
    assert x.get('availability') in ('HIGH','MEDIUM','LOW') and x['price']['securePerVcpu']<=.04 and x['vcpu']['min']<=2
    b=api('billing/balance')
    assert b['balanceAmount']>=.1 or b['billingMode'].lower()=='postpaid'
    spec=dict(revision=REV,name=TAG,cpu='cpu3g',vcpu=2,ram=8,disk=8,cloud='SECURE',image=IMAGE,threads=1,
              nominal_hourly_usd=x['price']['securePerVcpu']*2,limits_s=dict(case=1320,exit=1460,stop=1490,release=1492,total=1800),
              registration=REG,inputs=identities,code=meta(code),sources=mf,operations={k:meta(v.encode()) for k,v in ops.items()},
              outputs=OUT,scope='Train-inner 72 first six only. One real run. No Validation or Test.')
    return spec,src,ops,code
def request(spec,src,ops,code):
    assert (HERE/'armed').is_file() and not (HERE/'lease.json').exists()
    os.kill(int((HERE/'armed').read_text()),0)
    put(P+'source.json',code)
    put(P+'spec.json',encode(spec))
    t=int(time.time());lease=dict(t0=t,name=TAG,freeze=sha(encode(spec)))
    atomic('lease.json',encode(lease))
    event('t0',epoch=t)
    for _ in range(30):
        if (HERE/'ack').exists():break
        time.sleep(.25)
    assert int((HERE/'ack').read_text())==t
    put(P+'lease.json',encode(lease))
    grant=HERE/'pilot.grant'
    try:
        h=subprocess.check_output([sys.executable,'pilot/inputs.py',str(grant),str(t+1320)],cwd=HERE/'src',timeout=50,stderr=subprocess.DEVNULL).decode().strip()
        raw=grant.read_bytes();assert sha(raw)==h and grant.stat().st_mode&0o777==0o600
        g=json.loads(raw)
        assert g['reg']==REG and g['expires']==t+1320 and set(g['objects'])==set(NEEDED)
        for k,v in g['objects'].items():
            assert v['url'].startswith('https://') and 'Range' in v['headers']
            assert dict(sha256=v['sha256'],bytes=v['size'])==spec['inputs'][k]
        job=dict(t0=t,signed_at=time.time(),freeze=lease['freeze'],hashes=spec['sources'],source=src,worker=ops['worker.py'],monitor=ops['sitecustomize.py'],
             grant=raw.decode(),grant_digest=h,out={k:[signature(P+k,int(t+1490-time.time()),w) for w in (True,False)] for k in OUT})
        packed=zlib.compress(encode(job),9)
        assert json.loads(zlib.decompress(packed))==job
        digest=sha(packed);key=BASE+'temporary/'+TAG+'-'+digest[:18]
        atomic('tmpref',encode(dict(key=key,h=digest)))
        put(key,packed)
    finally:grant.unlink(missing_ok=True)
    event('grant_ready',count=len(NEEDED),expires=t+1320)
    assert time.time()<t+120 and not any(p['name']==TAG for p in pods())
    script='left=$(('+str(t+1460)+'-$(date +%s))); test "$left" -gt 0 || exit 2; exec timeout -k 5s "$left" python3 -u -c '+shlex.quote(ops['boot.py'])
    body=dict(name=TAG,image=IMAGE,cloud='SECURE',cpu=dict(id='cpu3g',vcpuCount=2),disk=8,ports=[],startSsh=False,startJupyter=False,
        entrypoint=['/bin/bash','-c'],cmd=[script],env=dict(SGR_JOB=signature(key,640),SGR_DIGEST=digest),
        restarts=dict(policy='NEVER',terminateOnExit=True),stopAt=st(t+1490))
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
    start=time.time()
    assert done['stage']=='complete' and done['verified'] and done['grant_deleted']
    assert done['freeze']==json.loads((HERE/'lease.json').read_bytes())['freeze']
    assert set(done['objects'])==set(OUT)-{'state.json','done.json'} or set(done['objects'])==set(OUT)-{'state.json','done.json','timings.json'}
    def one(k):
        b=get(P+k,done['objects'][k]['sha256']);assert meta(b)==done['objects'][k]
        return k,b
    with ThreadPoolExecutor(5) as ex:blobs=dict(ex.map(one,done['objects']))
    with tempfile.TemporaryDirectory(dir=HERE) as wd:
        for k in DATA:(Path(wd)/Path(k).name).write_bytes(blobs[k])
        verify_result=json.loads(subprocess.check_output([sys.executable,'pilot/readback.py',wd,'train_inner_72_first_six'],cwd=HERE/'src'))
        assert verify_result==done['real']==verify(Path(wd),'train_inner_72_first_six')
    event('independent',elapsed=time.time()-start,verified=True,outputs=len(blobs))
    receipt=encode(dict(checked_at=time.time(),done=meta(get(P+'done.json')),readback=verify_result,objects=done['objects']))
    atomic('readback.json',receipt)
    if 'host-readback.json' not in inventory():put(P+'host-readback.json',receipt)
def monitor(lease,pid):
    t=lease['t0'];last='';missing=0;erased=False
    while time.time()<t+1432:
        try:
            inv=inventory()
            if 'done.json' in inv:
                done=json.loads(get(P+'done.json'))
                event('receipt',stage=done['stage'],wall_s=round(done['end']-done['start'],3))
                if done['stage']=='complete':independent(done)
                else:event('worker_failure',detail=done.get('error',{}))
                break
            if 'state.json' in inv:
                phase=json.loads(get(P+'state.json'))['stage']
                if not erased:revoke(**json.loads((HERE/'tmpref').read_bytes()));erased=True;event('grant_bundle_removed')
                state=(phase,len([k for k in inv if k.startswith('real/')]))
                if state!=last:event('progress',phase=phase,files=state[1]);last=state
            p=lookup(pid)
            missing=missing+1 if p is None else 0
            if missing>=3:break
            if p is not None and p['status'] in ('ERROR','EXITED'):break
        except (ue.URLError,TimeoutError,ConnectionError) as e:event('transport',error=type(e).__name__)
        time.sleep(4)
def close(lease,pid):
    t=lease['t0']
    while time.time()<t+1785:
        try:
            if release(lease,pid):
                at=time.time()
                revoke(**json.loads((HERE/'tmpref').read_bytes()))
                rc=dict(t0=t,absent_at=at,seconds_to_absence=at-t,checked_at=time.time(),by_id=404,absent_by_id_and_name=True,
                        mounts=0,grant_bundle_absent=True,grant_expiry=t+1320,no_repeat=True,scheduled=False)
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
    if not (HERE/'readback.json').is_file():raise RuntimeError('inspect partial results, no retry')
if __name__=='__main__':
    try:main()
    except BaseException as e:
        event('error',kind=type(e).__name__,where=[(Path(t.filename).name,t.lineno) for t in traceback.extract_tb(e.__traceback__)[-6:]])
        sys.exit(1)
