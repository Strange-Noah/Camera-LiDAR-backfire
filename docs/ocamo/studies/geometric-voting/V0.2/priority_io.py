"""Single-writer d28a repair priority. No modification to the signed worker packages."""
import os,json,time,re
from unittest.mock import patch
import recover_io as io
from recover_io import v,r,p,g,D,HERE,ensure,enc,digest
PARENT='cc3e02bdff95b307d4f1bb41df9f5768f4877afd7e73b58686f0a752ff0ff1c2'
REPAIRS={io.ARC:io.ARC+'-r1',r.HEAD:io.READ}
ORIGINAL=io.register
INVENTORY=p.slots

def inventory():
    # A service quota response should not force replay of the entire checkpoint walk.
    for wait in [30,65,120,None]:
        try:return INVENTORY()
        except (ConnectionError,TimeoutError):
            if wait is None:raise
            print('INVENTORY_BACKOFF',wait,flush=True)
            time.sleep(wait)

class Priority(io.Recovery):
    def cycle(self,ready,op):
        # First walk in drive only reattaches archives. An unclaimed repair is
        # deferred to the full walk so all running regular jobs are counted.
        ready=list(ready)
        if ready and all(x.startswith('v02-arc') for x in ready) and io.ARC+'-r1' not in self.claimed:
            if not getattr(self,'primed',False):
                self.primed=True
                ready=[x for x in ready if x!=io.ARC]
        # Reconcile live claims before testing the slot count for pending work.
        # Without this partition, each iteration can skip both repairs at 5/5,
        # then release an ordinary job and refill with another ordinary job.
        pending=[k for k,t in REPAIRS.items() if k in ready and t not in self.claimed and k not in self.blocks]
        known=[k for k in ready if k in self.known and k not in pending]
        if pending:
            ensure(all(k in self.known for k in pending),'recovery missing original claim')
            # Defer new regular work until both repairs have a slot. Previously
            # admitted tasks remain eligible for polling in every iteration.
            ready=known+pending
        super().cycle(ready,op)

    def pause(self):
        # Explicit cooperative handover at a polling boundary only. No dynamic
        # code loading. The successor must acquire all original write locks.
        request=D/'priority.yield.json'
        if request.exists():
            a=json.loads(request.read_bytes())
            if a.get('pid')==os.getpid():
                ensure(self.owner.owned and a.get('action')=='yield-at-idle' and
                       a.get('parent')==PARENT and a.get('controller')==json.loads(
                       (D/'controller.json').read_bytes()),'invalid handoff')
                request.rename(D/('yield-'+str(os.getpid())+'.json'))
                print('PRIORITY_RELEASED',os.getpid(),flush=True)
                raise SystemExit(0)
        super().pause()

def register():
    ORIGINAL()
    pin=json.loads((D/'priority.code.json').read_bytes())
    ensure(digest(enc(io.RECORD))==PARENT and p.LIMIT==5,'priority plan')
    ensure(set(pin['files'])=={'priority_io.py','test_priority_io.py'} and
        re.fullmatch('[0-9a-f]{40}',pin['revision']) and all(
            digest((HERE/k).read_bytes())==h for k,h in pin['files'].items()),'priority code')
    entry=enc(dict(previous=PARENT,code=pin,cap=p.LIMIT,priority=list(REPAIRS.values()),
        order=['reconcile existing jobs','admit missing repairs','fill normal queue']))
    r.ORIGINAL(io.META+'priority.json',entry)
    print('PRIORITY_REGISTERED',digest(entry),flush=True)

def main():
    with patch.object(io,'register',register),patch.object(io,'Recovery',Priority),patch.object(p,'slots',inventory):
        io.main()
if __name__=='__main__':main()
