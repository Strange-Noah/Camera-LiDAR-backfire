"""Use free batch CPU slots for later d28a tasks while the serial owner runs.
Only formal.py owns acceptance, retry, checkpoint writes, freeze and scoring lock.
Both use the original conditional R2 claim. This helper never writes the owner lock.
"""
import fcntl,json,os,re,sys,time
from pathlib import Path
import parallel_d28a as p
from parallel_d28a import f,g,ensure,digest,enc
D=Path(__file__).resolve().parents[1]
ROOT=g.ref(p.PLAN)
def owner():
    with (D/'d28a.lock').open('rb') as a:
        try:fcntl.flock(a,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:return None
    info=json.loads((D/'controller.json').read_bytes())
    if info['revision']!=p.BASE or info['state']!='RESUME':return None
    # The owner logs a new STAGE before inspecting or sending any task.
    with (D/'study.log').open('rb') as r:
        r.seek(max(0,r.seek(0,2)-262144))
        for line in reversed(r.read().splitlines()):
            if line.startswith(b'STAGE '):return line.split()[1].decode()
    return None

def listing(arcs,batches,ordered):
    seq={}
    for tag,(s,a,ids) in batches.items():
        seq.setdefault(a,('archive',arcs[a]))
        seq[tag]=('run',(s,a,ids))
    for i,s in enumerate(ordered):seq['v02-score%03d-d28a'%i]=('score',s)
    ensure(len(seq)==420,'frozen queue')
    return seq

def base(tag):return tag.split('-d28a')[0]+'-d28a'

def room(head,external,running,reserved):
    # A free slot is always reserved for the owner even between its calls.
    return max(0,p.LIMIT-external-len(set(running)|set(reserved)|{head}))

def ready(seq,head,claimed,fronts,frozen):
    past=False
    for tag,(scope,data) in seq.items():
        if tag==base(head):past=True;continue
        if not past or tag in claimed:continue
        if scope=='run' and data[1] not in fronts:continue
        if scope=='score' and not frozen:continue
        yield tag

def observe(t,scope):
    # No accepted.json writes here, even when the owner has advanced mid-read.
    path=g.ref(t)
    if g.exists(path+'accepted.json'):
        return g.accepted(t) if scope=='archive' else {}
    state=g.terminal(t)
    if state in ('RUNNING','QUEUED','PENDING'):return None
    if state in ('ERROR','CANCELED','CANCELLED'):
        print('RETURN_TO_OWNER',t,state,flush=True)
        if g.exists(path+'temporary.grant'):
            g.s.delete_object(Bucket=g.B,Key=path+'temporary.grant')
            ensure(not g.exists(path+'temporary.grant'),'grant retirement')
        return {}
    ensure(state=='COMPLETE','provider status')
    g.inspect(t,False)
    pulse=json.loads(g.get(path+'heartbeat.json'))
    ensure(pulse['phase']=='ok','terminal pulse')
    spec=json.loads(g.get(path+'spec.json'))
    result=json.loads(g.get(path+'receipt.json',pulse['sha256']))
    ensure(spec['parent']==p.BASE and spec['tag']==t and spec['scope']==scope and
           spec['modules']=={k:digest(v.encode()) for k,v in g.modules().items()} and
           result['spec']==digest(enc(spec)),'upstream identity')
    if g.exists(path+'temporary.grant'):
        g.s.delete_object(Bucket=g.B,Key=path+'temporary.grant')
        ensure(not g.exists(path+'temporary.grant'),'grant retirement')
    return result

def serve():
    meta,m,_,ordered=p.prepare()
    arcs,batches=p.graph(meta,m)
    seq=listing(arcs,batches,ordered)
    rev=os.environ['OCAMO_AHEAD']
    sha=digest(Path(__file__).read_bytes())
    ensure(re.fullmatch('[a-f0-9]{40}',rev) and sha==os.environ['OCAMO_AHEAD_SHA'],'helper')
    ensure(digest(Path(p.__file__).read_bytes())=='cd1485a59588615796b0bdbc3edd3619f6320c3efd548f2ffe83ae263ee0e98e','base helper')
    if not owner():return
    f.immutable(ROOT+'lookahead-v1.json',enc(dict(base=p.BASE,revision=rev,sha256=sha,limit=p.LIMIT,
                matrix=m['task_hash'],accepted_by='formal.py',scope='disjoint subsequent CPU tasks')))
    claimed=p.Pump().claimed.intersection(seq)
    fronts={};frozen={};pending=set(claimed)
    while True:
        head=owner()
        if not head:return
        if base(head) not in seq:return
        claimed.add(base(head))
        ahead=set(list(seq)[list(seq).index(base(head))+1:])
        pending.intersection_update(ahead|set(arcs))
        # An archive may have been claimed by the owner since the previous poll.
        for a in arcs.keys()-fronts.keys():
            if a not in ahead:
                claimed.add(a);pending.add(a)
        for tag in sorted(pending):
            if tag==base(head):continue
            row=observe(tag,seq[tag][0])
            if row is None:continue
            pending.discard(tag)
            if tag in arcs and row:
                ensure(set(row['scenes'])==set(arcs[tag]),'archive scene set')
                fronts[tag]=row['scenes']
        if head.startswith('v02-score') and not frozen:
            frozen=json.loads(g.get(ROOT+'predictions.json'))
            ensure(set(frozen)==set(p.matrix(meta['population'])) and len(frozen)==10872,'global freeze')
        # Never read a truth object here. Only issue existing score jobs after
        # the serial owner published the complete lock and entered scoring.
        todo=list(ready(seq,head,claimed,fronts,bool(frozen)))
        if not todo and not pending and frozen:return
        if todo and len(pending|{base(head)})<p.LIMIT:
            ext,seen=p.slots()
            if head not in seen or owner()!=head:
                time.sleep(30);continue
            ensure({base(t) for t in seen}<=claimed,'unaccounted d28a work')
            free=room(head,ext,seen,pending-{base(head)})
            for t in todo[:free]:
                if owner()!=head:break
                ensure(t!=base(head) and t in ahead and t not in claimed,'owner boundary')
                if g.s.list_objects_v2(Bucket=g.B,Prefix=g.ref(t),MaxKeys=1)['KeyCount']:
                    claimed.add(t);pending.add(t);continue
                g.prefix=g.ref(t);g.ttl=42000
                kind,data=seq[t]
                if kind=='archive':job=f.front(meta,p.META,t[7:9],data)
                elif kind=='score':job=f.score(meta,p.META,data,frozen)
                else:
                    s,a,ids=data
                    job=f.predict(meta,p.META,s,a,fronts[a][s],ids)
                if owner()!=head or g.terminal(head)!='RUNNING':break
                if owner()!=head:break
                print('LOOKAHEAD',t,kind,int(time.time()),flush=True)
                try:g.submit(t,job,40500,True)
                except RuntimeError as exc:
                    if not str(exc).startswith('check exact remote slug before retry:'):raise
                    print('CONFIRM_EXISTING_ONLY',t,flush=True)
                claimed.add(t);pending.add(t)
        print('PREFETCH',head,sorted(pending),int(time.time()),flush=True)
        time.sleep(50)

def run():
    ensure(sys.platform=='darwin' and D==Path(os.environ['OCAMO_RUN_DIRECTORY']).resolve()
           and D.stat().st_uid==os.getuid(),'local scope')
    os.umask(0o077)
    with (D/'ahead.lock').open('a+') as lock:
        if not p.mac_d28a.exclusive(lock):return
        print('START_AHEAD',os.getpid(),int(time.time()),flush=True)
        try:f.retry_reads('ahead',serve)
        except Exception as exc:
            import traceback
            frames=[(Path(x.filename).name,x.lineno) for x in traceback.extract_tb(exc.__traceback__)[-6:]]
            print('STOP_AHEAD',type(exc).__name__,frames,flush=True)
            raise SystemExit(1) from None
        print('OWNER_ONLY',flush=True)
if __name__=='__main__':run()

