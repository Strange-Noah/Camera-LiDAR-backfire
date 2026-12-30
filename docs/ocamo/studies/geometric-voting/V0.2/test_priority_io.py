"""Offline regression of the real d28a admission order. No Kaggle or R2 access."""
from types import SimpleNamespace
from unittest.mock import patch
import contextlib,io
import priority_io as q
import test_recover_io as earlier
from priority_io import p,r

def simulate(cls,external=0,simultaneous=False):
    z=object.__new__(cls)
    z.owner=SimpleNamespace(owned=True,poll=lambda:True)
    z.reserving=False
    initial=['s'+str(i) for i in range(5-external)]
    z.claimed=set(initial)|set(q.REPAIRS)
    z.known=z.claimed.copy()
    z.live=set(initial);z.blocks={};z.seen=set();z.ext=external;z.next_scan=1e30
    done=set();finished=set();launch=[]
    def op(k):
        t=q.REPAIRS.get(k,k)
        if t in done:raise AssertionError('duplicate callback')
        if t in z.live:
            if t not in finished:raise p.Pending()
            z.live.remove(t);done.add(t)
            return
        if not z.room():raise p.Pending()
        assert t not in z.claimed
        z.claimed.add(t);launch.append(t);z.live.add(t)
        assert len(z.live)+external<=5
        raise p.Pending()
    def tick():
        ready=[r.HEAD,q.io.ARC]+initial+['fresh'+str(i) for i in range(12)]
        z.cycle([t for t in ready if q.REPAIRS.get(t,t) not in done],op)
    tick()
    assert not launch and not z.blocks
    finished.add(initial[0])
    if simultaneous:finished.add(initial[1])
    tick()
    if not simultaneous:finished.add(initial[1]);tick()
    tick()
    assert len(z.live)+external==5
    finished.add(initial[2]);tick()
    return launch

def test():
    with contextlib.redirect_stdout(io.StringIO()):
        with patch.object(q.io,'Recovery',q.Priority):
            earlier.check()
    assert simulate(q.Priority.__bases__[0])[:2]==['fresh0','fresh1']
    for external in (0,1,2):
        for together in (True,False):
            assert simulate(q.Priority,external,together)==list(q.REPAIRS.values())+['fresh0']
    with patch.object(q,'INVENTORY',side_effect=[ConnectionError(),(0,set())]),patch.object(q.time,'sleep') as sl:
        assert q.inventory()==(0,set())
        sl.assert_called_once_with(30)
    print('OFFLINE PASS prior starvation reproduced, two sequential/simultaneous vacancies, external CPU, retry, 5 slot ceiling and ordinary refill')
if __name__=='__main__':test()
