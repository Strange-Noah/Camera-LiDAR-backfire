"""d28a private CPU admission guard. Keep status uncertainty local to one claim."""
import json,os,re,sys,time,subprocess
from unittest.mock import patch
import priority_io as q
import repair_admission as a
from priority_io import p,r,v,g,D,HERE,digest,enc,ensure

ORIGINAL_REGISTER=q.register
PRIORITY='034d9f69bfce696b881a8a43b4f84e3793882cf7850bcad35ab97957957fbaa7'
RUNTIME={'guard_admission.py','repair_admission.py','test_guard_admission.py'}

def code_pin():
    pin=json.loads((D/'admission.code.json').read_bytes())
    ensure(set(pin['files'])==RUNTIME and re.fullmatch('[0-9a-f]{40}',pin['revision']) and
        all(digest((HERE/n).read_bytes())==h for n,h in pin['files'].items()),'guard version')
    return pin

def register():
    ORIGINAL_REGISTER()
    v.load(q.io.META+'priority.json',PRIORITY)
    pin=code_pin()
    body=enc(dict(previous=PRIORITY,cap=p.LIMIT,code=pin,grace=300,separation=120,
        policy='reserve unseen slot; two negative owner inventories; single conditional repair; initial predictions only'))
    r.ORIGINAL(a.ROOT+'guard.json',body)
    print('ADMISSION_GUARD',digest(body),flush=True)

class Guard(q.Priority):
    def step(self,tag,seconds,build):
        try:
            return super().step(tag,seconds,build)
        except ValueError as exc:
            # A provider status lookup failure carries no assertion about
            # the state of the simulation. Integrity errors still propagate.
            if str(exc)!='Kaggle status' or tag not in self.claimed:raise
            if not re.fullmatch(r'v02-s[0-9]{3}b[0-9]{2}-d28a',tag):raise
        if tag not in self.live:self.next_scan=0
        self.live.add(tag)
        if not hasattr(self,'observations'):self.observations={}
        obs=self.observations.setdefault(tag,dict(first=None,after=0))
        now=time.monotonic()
        if now>=obs['after']:
            obs['after']=now+120
            print('STATUS_PENDING',tag,flush=True)
            try:self.reconcile_missing(tag,obs,now)
            except (ConnectionError,TimeoutError,subprocess.TimeoutExpired) as e:
                print('ADMISSION_RECHECK',tag,type(e).__name__,flush=True)
            except ValueError as e:
                if str(e) not in ('absence unconfirmed','CPU slot','output present or incomplete'):raise
                obs['first']=None
                print('ADMISSION_HOLD',tag,flush=True)
        raise p.Pending()

    def reconcile_missing(self,tag,obs,now):
        if not self.owner.owned or g.exists(a.ROOT+tag+'-once.json'):return
        if g.exists(g.ref(tag)+'heartbeat.json'):return
        # A lost status response for a known submission must never trigger a send.
        marker='CONFIRM_EXISTING_ONLY '+tag
        if marker not in (D/'critical.log').read_text().splitlines():return
        a.stage(tag)
        grant=g.s.head_object(Bucket=g.B,Key=g.ref(tag)+'temporary.grant')
        if time.time()-grant['LastModified'].timestamp()<300:return
        if obs['first'] is None:
            a.absent(tag)
            obs['first']=time.monotonic()
            obs['after']=obs['first']+120
            return
        if now-obs['first']<120:return
        # repair() repeats the authenticated inventory, revalidates both
        # task and source, enforces the live cap and writes the one-send fence.
        ensure(tag in self.live,'unreserved admission')
        a.repair(tag,True)
        self.next_scan=0

def wait_for_yield(pid):
    import fcntl
    os.umask(0o077)
    with (D/'admission.wait.lock').open('a+') as w:
        ensure(p.mac_d28a.exclusive(w),'duplicate waiter')
        # Check all pins before requesting the original controller's normal exit.
        pin=code_pin()
        ensure((D/'controller.json').is_file() and not (D/'priority.yield.json').exists(),'pending handoff')
        current=json.loads((D/'controller.json').read_bytes())
        pump=json.loads((D/'critical.json').read_bytes())
        ensure(current['pid']==pump['pid']==pid and current['state']=='TIER3_OWNER'
               and pump['state']=='TIER3_PUMP' and current['revision']==p.BASE,'owner')
        g.connect()
        v.load(q.io.META+'priority.json',PRIORITY)
        v.load(a.ROOT+a.FIRST+'-once.json','f14e7e23a06e90337ec36f5899ec5847ec6c3db1ab76c812379bf27184dfe520')
        ensure(g.exists(g.ref(a.FIRST)+'heartbeat.json'),'first delivery')
        locks=['d28a.lock','cpu-four.lock','ahead.lock']
        rows=subprocess.check_output(['/usr/sbin/lsof','-Fnpc',*locks],cwd=D,text=True).splitlines()
        ensure([x for x in rows if x.startswith('p')]==['p'+str(pid)]
               and sorted(x[1:] for x in rows if x.startswith('n'))==sorted(locks),'controller locks')
        request=enc(dict(pid=pid,controller=current,parent=q.PARENT,action='yield-at-idle'))
        tmp=D/('admission-yield-%d.tmp'%os.getpid())
        tmp.write_bytes(request)
        ensure(not (D/'priority.yield.json').exists() and not (D/('yield-%d.json'%pid)).exists(),'old request')
        tmp.rename(D/'priority.yield.json')
        print('GUARD_WAIT',os.getpid(),pin['revision'],flush=True)
        with (D/'cpu-four.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            ensure((D/('yield-%d.json'%pid)).read_bytes()==request and code_pin()==pin,'handoff proof')
        print('GUARD_HANDOFF',int(time.time()),flush=True)

def main():
    if len(sys.argv)==3 and sys.argv[1]=='--takeover':
        wait_for_yield(int(sys.argv[2]))
        del sys.argv[1:]
    with patch.object(q,'register',register),patch.object(q,'Priority',Guard):
        q.main()

if __name__=='__main__':main()
