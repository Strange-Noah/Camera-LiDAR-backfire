"""One specific deferred d28a reverse audit. Run only during the old reader's idle wait."""
import json,os,re,subprocess,sys,time
from unittest.mock import patch
import queue_guard as q
from queue_guard import D, a, p, r, g, v, m, digest, enc, ensure
PIN='ffabb9b793edfaf180cb2f5bc3f16348dc355ca59863208b4cb7fc4c17f187b7'
TAG=q.CHECK

def identity():
    owner=json.loads((D/'controller.json').read_bytes())
    pump=json.loads((D/'critical.json').read_bytes())
    ensure(owner['state']=='TIER3_OWNER' and pump['state']=='TIER3_PUMP' and
           owner['pid']==pump['pid'] and owner['revision']==pump['revision']==p.BASE
           and not (D/'priority.yield.json').exists(),'owner changed')
    locks=['d28a.lock','cpu-four.lock','ahead.lock']
    found=subprocess.check_output(['/usr/sbin/lsof','-Fnpc',*locks],cwd=D,text=True).splitlines()
    ensure([i for i in found if i.startswith('p')]==['p'+str(owner['pid'])] and
           sorted(i[1:] for i in found if i.startswith('n'))==sorted(locks),'locks')
    return owner

def build():
    io=a.q.io
    io.RECORD=v.load(io.META+'plan.json',a.q.PARENT)
    meta=v.load(g.ref(p.META)+'receipt.json',p.f.META_SHA)
    mat=v.load(r.ROOT+'matrix.json')
    ensure(mat['task_hash']==digest(enc(p.matrix(meta['population']))) and
           len(meta['population'])==138,'population')
    parent=TAG.removesuffix('-check')
    s,ftag,ids=p.graph(meta,mat)[1][parent]
    ensure(not g.exists(r.ROOT+'checkpoints/%03d.json'%mat['order'].index(s)),'closed')
    front=g.accepted(ftag+'-r1' if ftag==io.ARC else ftag)
    # Read-only reconstruction using the registered worker and original journal verifier.
    obj=object.__new__(q.Queue)
    obj.sources={}
    obj.optimized=v.speed.worker()
    obj.fast=r.gate.fingerprint(obj.optimized)
    obj.resumer=v.replay_source(obj.optimized)
    src,n=obj.sources_for(TAG)
    ensure((len(src),len(ids),n)==(64,66,40),'replay dimensions')
    result=[]
    def read(t,seconds,builder):
        if t==parent+'-r1':
            return g.accepted(t)
        ensure(t==TAG and seconds==40500,'unexpected operation')
        result.append(q.rebuild(obj,t,lambda:v.prepare(builder(),src,{})))
        raise p.Pending()
    try:
        with patch.object(r.f,'step',read),patch.object(r.f,'predict',io.predict):
            r.f.run_batch(parent,ids,meta,p.META,s,ftag,front['scenes'][s])
    except p.Pending:
        pass
    ensure(len(result)==1 and result[0][0]['spec']==q.CHECK_SHA,'replay spec')
    return result[0]

def repair():
    r.check_files()
    g.connect()
    initial=identity()
    ensure(digest(q.record())==PIN and not g.exists(m.intent(TAG,0)) and
           m.next_attempt(TAG)==(0,None,q.CHECK_SHA),'one-shot fence')
    etag=q.stage(TAG)
    grant=g.ref(TAG)+'temporary.grant'
    head=g.s.head_object(Bucket=g.B,Key=grant)
    ensure(head['ETag']==etag and time.time()-head['LastModified'].timestamp()>300,'minimum age')
    first=q.absence(TAG)
    start=time.monotonic()
    print('REPLAY_FIRST',time.strftime('%T'),first['total'],flush=True)
    path=D/'critical.log'
    def idle():
        with path.open('rb') as f:
            f.seek(-2048,2)
            lines=f.read().decode(errors='replace').splitlines()
        return (bool(re.fullmatch('WAIT_NETWORK five [0-9]+ ValueError 300',lines[-1]))
                and lines[-2]=='accepted '+TAG.removesuffix('-check')+'-r1 2'
                and 0<=time.time()-path.stat().st_mtime<105)
    while not idle() or time.monotonic()-start<120:
        ensure(time.monotonic()-start<1000,'no idle window')
        time.sleep(3)
    ensure(identity()==initial and etag==q.stage(TAG),'claim changed')
    summary,current,payload,boot=build()
    second=q.absence(TAG)
    ext,active=p.slots()
    ensure(ext==0 and not active and etag==current==q.stage(TAG) and
           identity()==initial and m.next_attempt(TAG)==(0,None,q.CHECK_SHA)
           and time.monotonic()-start>=120 and idle(),'reservation changed')
    body=enc(dict(summary,attempt=0,previous=None,protocol=m.ROOT,clock=time.time(),
                  first=first,inventory=second,external=ext,active=[],policy=PIN,
                  repair=digest((D/'V0.2'/'resume_check_once.py').read_bytes())))
    g.put(m.intent(TAG,0),body)
    ensure(q.stage(TAG)==etag and idle(),'changed after intent')
    g.s.put_object(Bucket=g.B,Key=grant,Body=payload,IfMatch=etag)
    ensure(g.get(grant,digest(payload))==payload and idle(),'conditional renewal')
    q.stage(TAG)
    state,delay=q.dispatch(TAG,boot)
    clock=time.time()
    until=clock+max(delay,m.BACKOFF[0]) if state=='HTTP_429' else 0
    g.put(m.outcome(TAG,0),enc(dict(intent=digest(body),state=state,clock=clock,until=until)))
    print('REPLAY_ADMISSION',time.strftime('%T'),state,int(until),flush=True)

if __name__=='__main__':
    ensure(sys.platform=='darwin' and os.environ.get('OCAMO_HOST_MODE')=='approved-mac-d28a'
           and os.getcwd()==str(D) and sys.argv[1:]==['--restore-check'],'entry')
    with (D/'admission.wait.lock').open('a+') as lock:
        ensure(p.mac_d28a.exclusive(lock),'handover in progress')
        repair()
