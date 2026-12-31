"""Network-free guard tests, with the pinned d28a queue and five-slot limit."""
import contextlib,io,types,datetime
from unittest.mock import patch
import guard_admission as m
import test_priority_io as priority
from guard_admission import p,q,g,a
T='v02-s061b00-d28a'
def instance():
    x=object.__new__(m.Guard)
    x.owner=types.SimpleNamespace(owned=True,poll=lambda:True)
    x.live=set();x.known={T};x.claimed={T};x.blocks={};x.seen=set()
    x.ext=0;x.next_scan=1e30;x.reserving=False
    return x

def isolation():
    x=instance()
    def run(tag):
        if tag==T:return x.step(tag,40500,None)
        x.live.add(tag);x.claimed.add(tag);raise p.Pending()
    with patch.object(q.Priority,'step',side_effect=ValueError('Kaggle status')),patch.object(m.Guard,'reconcile_missing') as rec,patch.object(p,'slots',return_value=(0,set())):
        x.cycle([T,'a','b','c','d','e'],run)
        assert x.live=={T,'a','b','c','d'} and rec.call_count==1 and not x.blocks
        x.cycle([T,'a','b','c','d','e'],run)
        assert len(x.live)==5 and rec.call_count==1
    with patch.object(q.Priority,'step',side_effect=ValueError('mixed revision')):
        try:run(T)
        except ValueError as e:assert str(e)=='mixed revision'
        else:raise AssertionError('integrity error swallowed')
    with patch.object(q.Priority,'step',return_value='accepted'):
        assert run(T)=='accepted'

def negatives():
    x=instance();x.live.add(T)
    obs=dict(first=None,after=0)
    head=types.SimpleNamespace(head_object=lambda **kw:dict(LastModified=datetime.datetime.fromtimestamp(0)))
    with patch.object(g,'B','offline',create=True),patch.object(g,'s',head,create=True),patch.object(g,'exists',return_value=False) as exists,patch.object(a,'stage'),patch.object(a,'repair') as send,patch.object(a,'absent') as inventory,patch('pathlib.Path.read_text',return_value='') as log,patch.object(m.time,'monotonic',return_value=1000):
        x.reconcile_missing(T,obs,1000)
        assert inventory.call_count==send.call_count==0
        log.return_value='CONFIRM_EXISTING_ONLY '+T
        exists.side_effect=lambda k:k.endswith('heartbeat.json')
        x.reconcile_missing(T,obs,1000)
        assert inventory.call_count==send.call_count==0
        exists.side_effect=None
        x.reconcile_missing(T,obs,1000)
        assert inventory.call_count==1 and send.call_count==0
        x.reconcile_missing(T,obs,1119)
        send.assert_not_called()
        x.reconcile_missing(T,obs,1120)
        send.assert_called_once_with(T,True)
        exists.return_value=True
        x.reconcile_missing(T,obs,1500)
        assert send.call_count==1

def fencing():
    with patch.object(a,'build',return_value=({'episodes':66,'n':39},'etag',b'grant','code')),patch.object(a,'absent',return_value={'total':635}),patch.object(p,'slots',return_value=(0,{T})) as slots,patch.object(a,'stage',return_value='etag'),patch.object(g,'exists',return_value=True),patch.object(g,'put') as put,patch.object(a.subprocess,'run') as send:
        for count,live,reason in [(0,{T},'CPU slot'),(5,set(),'CPU slot'),(0,set(),'repair already attempted')]:
            slots.return_value=(count,live)
            try:a.repair(T,True)
            except ValueError as e:assert str(e)==reason
            else:raise AssertionError(reason)
        assert send.call_count==put.call_count==0

def handoff():
    import subprocess,tempfile,sys,os,json,time
    from pathlib import Path
    with tempfile.TemporaryDirectory() as root:
        child="""import os,sys,time,json
from pathlib import Path
from types import SimpleNamespace
import priority_io as q
q.D=d=Path(sys.argv[1]);pid=os.getpid()
handles=[(d/k).open('a+') for k in ['cpu-four.lock','ahead.lock','d28a.lock']]
assert all(q.p.mac_d28a.exclusive(h) for h in handles)
(d/'controller.json').write_bytes(q.enc(dict(pid=pid,revision=q.p.BASE,state='TIER3_OWNER')))
(d/'critical.json').write_bytes(q.enc(dict(pid=pid,state='TIER3_PUMP')))
x=object.__new__(q.Priority);x.owner=SimpleNamespace(owned=True)
print('ready',flush=True)
for i in range(200):
 if (d/'priority.yield.json').exists():
  x.pause()
 time.sleep(.05)
sys.exit(4)
"""
        with subprocess.Popen([sys.executable,'-B','-c',child,root],cwd=m.HERE,text=True,stdout=subprocess.PIPE) as prior:
            assert prior.stdout.readline().strip()=='ready'
            with patch.object(m,'D',Path(root)),patch.object(m,'code_pin',return_value={'revision':'test'}),patch.object(m.g,'connect'),patch.object(m.v,'load'),patch.object(m.g,'exists',return_value=True):
                m.wait_for_yield(prior.pid)
            assert prior.wait(timeout=5)==0 and 'PRIORITY_RELEASED' in prior.stdout.read()
            for name in ['cpu-four.lock','ahead.lock','d28a.lock']:
                with (Path(root)/name).open('a+') as f:assert p.mac_d28a.exclusive(f)

if __name__=='__main__':
    assert __debug__
    with contextlib.redirect_stdout(io.StringIO()):
        isolation();negatives();fencing();handoff()
        assert priority.simulate(m.Guard)==list(q.REPAIRS.values())+['fresh0']
    print('PASS cooperative handoff, status isolation, 5-slot ceiling, unconfirmed send marker, pulse, absence checks, timing, send fence, validation and admission order')
