"""Admit only gated packages; grandfather exactly the eight existing d28a claims."""
import os,sys,json,re,time,subprocess,traceback
from pathlib import Path
from unittest.mock import patch
import speed_gate as speed
from speed_gate import p,g,c,r,ROOT,D,digest,enc,ensure
RUN='throughput-v1.json'
PLAN='bb4f83a43f12de1dc17b31ff6e0ea5653deeb9e268b3d8e718cfcf71b729eaf8'
PRIOR=frozenset([r.HEAD,r.FAILED,speed.OLD]+['v02-arc%02d-d28a'%i for i in (4,6,8,9,10)])
FULL=PRIOR-{speed.OLD}

def check_control():
    pin=json.loads((D/'throughput.code.json').read_bytes())
    ensure(set(pin['files'])=={'throughput.py','test_throughput.py','status_critical.py'}
           and re.fullmatch('[0-9a-f]{40}',pin['revision']),'control files')
    for n,h in pin['files'].items():ensure(digest((D/'V0.2'/n).read_bytes())==h,'control drift')
    ensure((D/'speed.handoff.json').exists() and c.CAP==4,'handoff')
    return pin

def register():
    pin=check_control()
    c.register()
    plan=json.loads(g.get(ROOT+speed.GATE,PLAN))
    ensure(plan['code']==speed.bind() and plan['modules']==r.gate.fingerprint(speed.worker()),'source drift')
    # Only the compute slot just released by the archive is used for validation.
    while not g.inspect(speed.TAG,True):
        print('WAIT_FOR_EQUIVALENCE',flush=True)
        time.sleep(30)
    receipt=speed.verify()
    checks=g.accepted(speed.TAG)['checks']
    ensure(len(checks)==4 and {x['uid'] for x in checks}=={x['uid'] for x in plan['cases']},'jobs')
    existing=p.Pump().claimed
    ensure(PRIOR<=existing and (g.exists(ROOT+RUN) or existing==PRIOR),'unregistered claims')
    lock=enc(dict(code=pin,gate=PLAN,receipt=receipt,modules=plan['modules'],
                  cap=c.CAP,original=sorted(FULL),compact=[speed.OLD],score='original compact reader',
                  workers=dict(run=4,archive=4,retry1=3,retry2=1),version='d28a-critical-1'))
    r.ORIGINAL(ROOT+RUN,lock)
    print('SPEED_ACCEPTED',receipt,digest(lock),flush=True)

class Fast(c.Four):
    def __init__(self,owner,src):
        super().__init__(owner,src)
        self.optimized=speed.worker()
        self.fast=r.gate.fingerprint(self.optimized)

    def expected(self,t,actual=None):
        if t in FULL:return self.full
        if t==speed.OLD or t.startswith('v02-score'):return self.lean
        # An already active original owner can finish or retry its own full batch.
        if t.startswith(r.HEAD+'-') and actual==self.full:return self.full
        return self.fast

    def step(self,tag,seconds,build):
        if not self.check_owner() and tag.startswith(r.HEAD):raise p.Pending()
        if tag.startswith('v02-score'):ensure(self.owner.owned,'score lock')
        if tag.startswith(r.HEAD+'-') and g.exists(g.ref(tag)+'spec.json'):self.claimed.add(tag)
        if tag in self.claimed:
            a=json.loads(g.get(g.ref(tag)+'spec.json'))
            ensure(a['parent']==p.BASE and a['tag']==tag and
                   a['modules']==self.expected(tag,a['modules']),'mixed revision')
            result=p.Pump.step(self,tag,seconds,build)
            if tag.startswith('v02-arc') and tag not in FULL:
                pipe=result['pipeline']
                ensure(pipe['workers']==4 and pipe['channels']==7*len(result['scenes']),'pipeline closure')
            return result
        ensure(tag not in PRIOR,'no legacy resubmission')
        scoring=tag.startswith('v02-score')
        src=self.src if scoring else self.optimized
        def prepare():
            job=build()
            if scoring:
                ensure(job['mode']=='score' and job['prediction_lock'],'score only')
            else:
                ensure('truth' not in job and job['mode'] in ('run','replay','archive'),'blind')
                if job['mode']!='archive':
                    job['processes']=1 if '-r2' in tag or tag.startswith(r.FAILED) else 3 if '-r1' in tag else 4
            return job
        with patch.object(g,'modules',lambda:src):
            return p.Pump.step(self,tag,seconds,prepare)

    def recover(self,tag,ids,n):
        path=g.ref(tag)
        spec=json.loads(g.get(path+'spec.json'))
        ensure(spec['modules']==self.expected(tag,spec['modules']),'recovery source')
        if g.exists(path+'heartbeat.json') and json.loads(g.get(path+'heartbeat.json')).get('kind')=='BrokenProcessPool':
            x=r.pool_loss(tag,ids,n,spec['modules'])
            r.ORIGINAL(path+'partial.json',enc(x))
            return x
        return r.RECOVER(tag,ids,n)

def main():
    os.umask(0o077)
    ensure(sys.platform=='darwin' and len(sys.argv)==1,'host')
    with (D/'cpu-four.lock').open('a+') as a,(D/'ahead.lock').open('a+') as b:
        ensure(p.mac_d28a.exclusive(a) and p.mac_d28a.exclusive(b),'already active')
        owner=r.Handoff()
        try:
            subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(os.getpid())],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            r.mark('SPEED_CHECK',cap=c.CAP)
            r.f.retry_reads('speed-gate',register)
            with patch.object(r,'Critical',Fast):
                r.f.retry_reads('speed',lambda:r.serve(owner))
        except Exception as exc:
            frames=[(Path(v.filename).name,v.lineno) for v in traceback.extract_tb(exc.__traceback__)[-8:]]
            r.mark('SPEED_STOP',kind=type(exc).__name__,frames=frames)
            raise SystemExit(1) from None
        finally:owner.lock.close()
if __name__=='__main__':main()
