"""d28a: cap our own sessions at four on the shared five-slot account.
Preserve all existing claims, providers, task keys, numerical code and scoring.
"""
from pathlib import Path
from unittest.mock import patch
import os,sys,json,time,subprocess,traceback,fcntl,re
import tier3_run as r
from tier3_run import p,g,D,ROOT,enc,ensure,digest
CAP=4
PARENT='24be6bc3ff4a199b3fbb20ec3a03b75d642bcb2c319c39594cf5f6d3ebbde2d4'
POLICY='cpu-four-v1.json'

class Four(r.Critical):
    def room(self):
        # The head owner is already part of live. Poll the handoff even at capacity.
        self.check_owner()
        if len(self.live)>=CAP:return False
        # The upstream check refreshes the provider view, validates claims and
        # accounts for outside sessions. The reserved slot can be in use already.
        return super().room() and len(self.live|self.seen)<CAP

def policy():
    pin=json.loads((D/'cpu-four.code.json').read_bytes())
    ensure(re.fullmatch('[0-9a-f]{40}',pin['revision']) and
           pin['sha256']==digest(Path(__file__).read_bytes()),'four revision')
    base=r.check_files()
    ensure(p.LIMIT==5 and CAP==4 and base['revision']=='8718fc78432dc9329ae775a6690b51f9cb3bbf77','parent')
    g.connect()
    old=json.loads(g.get(ROOT+'critical-v1.json',PARENT))
    ensure(old['code']==base and old['modules']==r.gate.fingerprint(r.gate.source()),'worker changes')
    return enc(dict(code=pin,critical=PARENT,matrix=old['matrix'],account=p.LIMIT,own=CAP,
                    admission='min(4,max(0,5-other_cpu))',drain='no cancellation',scope='d28a'))

def register():
    data=policy()
    r.ORIGINAL(ROOT+POLICY,data)
    print('CPU_POLICY_VERIFIED',CAP,digest(data),flush=True)

def take_guard(guard):
    # One administrative transfer from the original scheduler. No signals, no
    # worker actions. A primary process is still following the full-format head.
    if p.mac_d28a.exclusive(guard):
        ensure((D/'cpu-four.handoff.json').exists(),'first launch requires live predecessor')
        return
    ctl=D/'controller.json'
    aux=D/'critical.json'
    prev=ctl.read_bytes()
    main=json.loads(prev);old=json.loads(aux.read_bytes())
    ensure(not (D/'cpu-four.handoff.json').exists() and main['state']=='DRAINING_FULL_RECORDS'
           and old['state']=='TIER3_PUMP' and old['revision']==main['revision']==p.BASE
           and r.stage()==r.HEAD and main['pid']!=old['pid'],'not original live pair')
    ensure(len([v for v in (D/'critical.log').read_bytes().splitlines() if v.startswith(b'CPU_FOUR_ACTIVE')])==0,
           'already upgraded')
    with (D/'d28a.lock').open('rb') as primary:
        ensure(not p.mac_d28a.exclusive(primary),'primary absent')
    # The old helper only dispatches while its owner state is recognized.
    # Temporarily revoke that dispatch role and wait for it to relinquish the lock.
    notice=enc(dict(main,state='CPU_CAP_HANDOFF',successor=os.getpid(),cap=CAP))
    tmp=D/'owner.cpu-four.tmp'
    tmp.write_bytes(notice)
    ensure(ctl.read_bytes()==prev,'owner changed')
    tmp.replace(ctl)
    fcntl.flock(guard,fcntl.LOCK_EX)
    stopped=json.loads(aux.read_bytes())
    ensure(ctl.read_bytes()==notice and r.stage()==r.HEAD,'unexpected primary transition')
    tmp.write_bytes(prev);tmp.replace(ctl)
    ensure(stopped.get('state')=='TIER3_STOP' and stopped.get('pid')==old['pid'] and
           stopped.get('kind')=='ValueError' and ['tier3_run.py',56] in stopped.get('frames',[]),
           'unexpected scheduler exit')
    with (D/'cpu-four.handoff.json').open('xb') as out:
        out.write(enc(dict(before=old,notice=json.loads(notice),released=stopped,when=time.time())))
    print('CPU_FOUR_TRANSFER',old['pid'],os.getpid(),flush=True)

def main():
    os.umask(0o077)
    ensure(sys.platform=='darwin' and len(sys.argv)==1,'runtime')
    with (D/'cpu-four.lock').open('a+') as own, (D/'ahead.lock').open('a+') as guard:
        ensure(p.mac_d28a.exclusive(own),'already running')
        r.f.retry_reads('four verification',register)
        take_guard(guard)
        owner=r.Handoff()
        try:
            subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(os.getpid())],
                             stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            print('CPU_FOUR_ACTIVE',CAP,p.LIMIT,flush=True)
            r.mark('CHECKING_TIER3',cap=CAP)
            with patch.object(r,'Critical',Four):
                r.f.retry_reads('critical',lambda:r.serve(owner))
        except Exception as exc:
            frames=[(Path(v.filename).name,v.lineno) for v in traceback.extract_tb(exc.__traceback__)[-8:]]
            r.mark('TIER3_STOP',kind=type(exc).__name__,frames=frames)
            raise SystemExit(1) from None
        finally:owner.lock.close()

if __name__=='__main__':main()
