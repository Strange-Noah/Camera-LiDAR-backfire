"""One-shot release only. No create action, service install or recurring timer."""
from cloud import *
st=iso
import re
def ident(p,lease):
    assert p['name']==TAG and p.get('cpu') and not p.get('gpu') and not p.get('mounts')
    assert re.fullmatch('[a-zA-Z0-9_-]{4,80}',p['id'])
    assert abs(dt.datetime.fromisoformat(p['stopAt'].replace('Z','+00:00')).timestamp()-(lease['t0']+15550))<1
    when=dt.datetime.fromisoformat(p['createdAt'].replace('Z','+00:00')).timestamp()
    assert lease['t0']-3<=when<=lease['t0']+15550
    if (HERE/'pod.id').is_file():assert (HERE/'pod.id').read_text()==p['id']
def lookup(pid):
    try:return api('pods/'+pid,timeout=9)
    except ue.HTTPError as e:
        if e.code==404:return None
        raise
def release(lease,pid):
    p=lookup(pid)
    if p is not None:
        ident(p,lease)
        try:api('pods/'+pid,delete=True,timeout=10)
        except ue.HTTPError as e:
            if e.code!=404:raise
    return lookup(pid) is None and not any(q['id']==pid or q['name']==TAG for q in pods())
def revoke(key,h):
    assert key==BASE+'temporary/'+TAG+'-'+h[:18]
    if s.list_objects_v2(Bucket=B,Prefix=key,MaxKeys=1)['KeyCount']:
        get(key,h)
        s.delete_object(Bucket=B,Key=key)
    assert not s.list_objects_v2(Bucket=B,Prefix=key,MaxKeys=1)['KeyCount']
def guard():
    os.umask(0o077)
    assert not any(p['name']==TAG for p in pods())
    (HERE/'armed').write_text(str(os.getpid()))
    t=time.time()
    while not (HERE/'lease.json').exists():
        if time.time()-t>480 or (HERE/'abort').exists():return
        time.sleep(.5)
    lease=json.loads((HERE/'lease.json').read_bytes())
    t=lease['t0'];assert 0<=time.time()-t<120 and lease['name']==TAG
    (HERE/'ack').write_text(str(t))
    while time.time()<t+16190:
        if (HERE/'released.json').exists() or (HERE/'abort').exists():return
        if time.time()<t+15555:
            time.sleep(2);continue
        try:
            if (HERE/'pod.id').exists():pid=(HERE/'pod.id').read_text()
            else:
                targets=[x for x in pods() if x['name']==TAG]
                if not targets:return
                p,=targets;ident(p,lease);pid=p['id']
            if release(lease,pid):
                (HERE/'guard.release').write_text(st())
                if (HERE/'tmpref').exists():revoke(**json.loads((HERE/'tmpref').read_bytes()))
                return
        except Exception as e:print(st(),type(e).__name__,flush=True)
        time.sleep(5)
if __name__=='__main__':guard()
