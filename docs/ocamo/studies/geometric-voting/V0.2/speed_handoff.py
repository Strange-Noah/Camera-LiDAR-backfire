"""d28a one-time administrative handoff. Never stop a cloud worker."""
import json,os,time,fcntl
from pathlib import Path
import cpu_four as c
from cpu_four import D,r,p,g,enc,ensure
def change():
    os.umask(0o077)
    c.register()
    path=D/'controller.json';aux=D/'critical.json'
    saved=path.read_bytes()
    main=json.loads(saved);old=json.loads(aux.read_bytes())
    done=D/'speed.handoff.json'
    assert not done.exists() and old['state']=='TIER3_PUMP' and main['state']=='DRAINING_FULL_RECORDS' and r.stage()==r.HEAD
    with (D/'cpu-four.lock').open('a+') as guard,(D/'d28a.lock').open('rb') as primary:
        assert not p.mac_d28a.exclusive(primary) and not p.mac_d28a.exclusive(guard)
        notice=enc(dict(main,state='SPEED_HANDOFF',cap=4))
        tmp=D/'speed.owner.tmp'
        tmp.write_bytes(notice)
        assert path.read_bytes()==saved
        tmp.replace(path)
        fcntl.flock(guard,fcntl.LOCK_EX)
        assert path.read_bytes()==notice and r.stage()==r.HEAD
        tmp.write_bytes(saved);tmp.replace(path)
        new=json.loads(aux.read_bytes())
        assert new['state']=='TIER3_STOP' and new['pid']==old['pid'] and ['tier3_run.py',56] in new['frames']
        with done.open('xb') as out:out.write(enc(dict(before=old,released=new,when=time.time(),change='throughput',cap=4)))
        print('scheduler handoff complete; active tasks unaffected')
if __name__=='__main__':change()
