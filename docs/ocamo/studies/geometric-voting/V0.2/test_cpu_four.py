"""Local synthetic, no account access or real runs. Exercise actual handoff and graph."""
import contextlib,subprocess,sys,io,os,tempfile,time,json,fcntl,traceback
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import cpu_four as c
import tier3_run as r
from tier3_run import p,enc

def slots():
    q=c.Four.__new__(c.Four)
    q.reserving=False
    q.owner=SimpleNamespace(poll=lambda:True)
    q.claimed=set('abcde')
    for ext in range(6):
        for n in range(6):
            q.live=set('abcde'[:n])
            q.next_scan=0
            with patch.object(p,'slots',lambda:(ext,set(q.live))):
                assert q.room()==(n<min(4,5-ext))
    # A provider-only claim also takes a slot. A queued one must not be doubled.
    q.live=set('abc');q.next_scan=0
    with patch.object(p,'slots',lambda:(0,set('abcd'))):assert not q.room()
    for other in (0,1):
        q.live=set('abcde')
        with patch.object(p,'slots',lambda:(other,set(q.live))):
            assert not q.room()
            q.live.remove('e');q.next_scan=0;assert not q.room()
            q.live.remove('d');q.next_scan=0;assert q.room()
            q.live.add('d');assert not q.room()
    print('PASS: 5 -> 4 -> 3 -> 4; 36 account combinations and provider-only occupancy')

def predecessor(d):
    r.D=d
    with (d/'ahead.lock').open('a+') as a:
        assert p.mac_d28a.exclusive(a)
        own=r.Handoff()
        assert not own.poll()
        r.mark('TIER3_PUMP')
        try:
            for _ in range(500):
                own.poll();time.sleep(.01)
            raise AssertionError('no request')
        except ValueError as e:
            assert str(e)=='unrelated owner'
            frames=[(Path(x.filename).name,x.lineno) for x in traceback.extract_tb(e.__traceback__)[-8:]]
            r.mark('TIER3_STOP',kind='ValueError',frames=frames)
        finally:own.lock.close()

def transfer():
    with tempfile.TemporaryDirectory() as t:
        d=Path(t)
        with (d/'d28a.lock').open('a+') as owner,patch.object(c,'D',d),patch.object(r,'D',d):
            assert p.mac_d28a.exclusive(owner)
            before=enc(dict(revision=p.BASE,state='DRAINING_FULL_RECORDS',pid=os.getpid()))
            (d/'controller.json').write_bytes(before)
            (d/'critical.log').touch()
            (d/'study.log').write_text('STAGE '+r.HEAD+' 1\n')
            with subprocess.Popen([sys.executable,__file__,'test-child',t],stdout=subprocess.DEVNULL) as proc:
                for _ in range(500):
                    if (d/'critical.json').exists():break
                    time.sleep(.01)
                assert (d/'critical.json').exists()
                with (d/'ahead.lock').open('a+') as a:c.take_guard(a)
                assert proc.wait(timeout=5)==0
            assert (d/'controller.json').read_bytes()==before and (d/'cpu-four.handoff.json').exists()
            with (d/'ahead.lock').open('a+') as a:c.take_guard(a)
    print('PASS: primary unchanged, predecessor released only the auxiliary lock, restart OK')

def graph():
    import test_tier3_run
    for cls,cap in [(c.Four,4),(r.Critical,5)]:
        with contextlib.redirect_stdout(io.StringIO()),patch.object(r,'Critical',cls):
            test_tier3_run.trial(cap)
        print('PASS: simulated graph cap',cap,'420 jobs and 10,872 distinct keys')
if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='test-child':predecessor(Path(sys.argv[2]))
    else:slots();transfer();graph()
