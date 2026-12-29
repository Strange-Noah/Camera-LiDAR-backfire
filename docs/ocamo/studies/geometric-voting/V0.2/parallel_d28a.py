"""Bounded, single-writer scheduling overlay for the already registered d28a study.
The science tree, data, task IDs and acceptance functions belong to BASE.
Only eligible tasks overlap. All signing and all commits run in one thread.
"""
import datetime, json, os, re, subprocess, sys, time
from pathlib import Path
LIMIT=5
BASE='81ead1629bcf6098b3f21fcab92bd1f719208039'
PLAN='v02-plan-d28a'
META='v02-meta-d28a'

def account():
    # Run in the installed Kaggle client interpreter. Emit only a slot count
    # and our own active slugs. List metadata omits accelerator flags.
    from kaggle import api
    from kaggle.api.kaggle_api_extended import ApiGetKernelRequest
    from concurrent.futures import ThreadPoolExecutor
    cutoff=datetime.datetime.now(datetime.timezone.utc).timestamp()-14*3600
    rows=[]
    for page in range(1,21):
        batch=api.kernels_list(mine=True,page_size=40,page=page,sort_by='dateRun')
        if not batch:break
        for v in batch:
            t=v.last_run_time
            if t is None or t.replace(tzinfo=datetime.timezone.utc).timestamp()>=cutoff:rows.append(v)
        if len(batch)<40 or batch[-1] not in rows:break
    else:raise RuntimeError('account inventory incomplete')
    def inspect(v):
        state=str(api.kernels_status(v.ref).status).split('.')[-1]
        if state in ('CANCELED','CANCELLED','CANCEL_ACKNOWLEDGED','COMPLETE','ERROR'):return None
        owner,slug=v.ref.split('/')
        if slug.startswith('ocamo-v02-') and '-d28a' in slug:return slug[6:]
        req=ApiGetKernelRequest();req.user_name=owner;req.kernel_slug=slug
        with api.build_kaggle_client() as c:
            md=c.kernels.kernels_api_client.get_kernel(req).metadata
            return None if md.enable_gpu or md.enable_tpu else 'external'
    with ThreadPoolExecutor(4) as pool:out=list(pool.map(inspect,rows))
    print('SLOTS',json.dumps([out.count('external'),sorted(x for x in out if x and x!='external')]))

if __name__=='__main__' and sys.argv[1:]==['account']:
    account()
    sys.exit(0)

import formal as f
import gateway as g
import admission,mac_d28a
from cloudio import digest,ensure,enc
from panel import matrix
from prepare_v import CAM

def slots():
    p=subprocess.run([os.environ['KAGGLE_PYTHON'],str(Path(__file__).resolve()),'account'],
                     timeout=120,capture_output=True,text=True)
    if p.returncode:raise ConnectionError('account inventory')
    lines=[x[6:] for x in p.stdout.splitlines() if x.startswith('SLOTS ')]
    if len(lines)!=1:raise ConnectionError('account result')
    ext,own=json.loads(lines[0])
    ensure(isinstance(ext,int) and ext>=0 and isinstance(own,list),'slot response')
    print('CPU_OCCUPIED',ext,own,flush=True)
    return ext,set(own)

def pinned():
    root=Path(__file__).resolve().parents[1]
    code=json.loads((root/'code.json').read_bytes())
    ensure(os.environ['OCAMO_REVISION']==code['revision']==BASE and
           os.environ['OCAMO_HOST_MODE']=='approved-mac-d28a','controller version')
    ensure(digest(Path(f.__file__).read_bytes())=='1b160df0561cc46048a6127c5b94238cf777ab557a6bee253287407a603dda8d','formal code')
    for name,h in code['files'].items():ensure(digest((root/name).read_bytes())==h,'local file changed')

def prepare():
    pinned()
    g.connect()
    root=g.ref(PLAN)
    sha=admission.POSITIVE
    signed=dict(revision=BASE,positive_sha=sha,registry=f.MANIFEST,abc=g.abc,
                controller=digest(Path(f.__file__).read_bytes()),coverage=f.COVERAGE_RECEIPT,
                modules={k:digest(v.encode()) for k,v in g.modules().items()},
                previous=f.BASE_REG,metadata=f.META_SHA)
    g.get(root+'registration.json',f.BASE_REG)
    ensure(g.get(root+'continuation.json')==enc(signed),'continuation')
    p=g.ref(META)
    ack=json.loads(g.get(p+'accepted.json'))
    ensure(ack['revision']==f.BASE_REV and ack['retired'] and ack['provider']=='COMPLETE' and
           not g.exists(p+'temporary.grant') and ack['receipt']==f.META_SHA,'metadata')
    spec=json.loads(g.get(p+'spec.json',f.META_SPEC))
    meta=json.loads(g.get(p+'receipt.json',f.META_SHA))
    ensure(spec['modules']==signed['modules'] and meta['spec']==f.META_SPEC,'metadata code')
    pop=meta['population'];plan=matrix(pop)
    f.match_coverage(f.coverage(sha),meta,plan)
    ensure(len(pop)==138 and len(plan)==meta['events']==10872 and meta['new_logs']==50,'population')
    for s,x in meta['inputs'].items():
        ensure(all(plan[u][:2]==(s,CAM[c]) for u,c in x['tasks'].items()),'camera')
    checked=f.approved_reuse(meta,'d28a')
    size=f.capacity([r for p,r in checked.values()])
    def priority(s):return (['fit','inner','validation','extension'].index(pop[s]['split']),s)
    ordered=sorted(set(pop)-set(checked),key=priority)
    m=dict(task_hash=digest(enc(plan)),frames=sum(v[-1] for v in plan.values()),scenes=len(pop),
           logs=meta['new_logs'],batch=size,order=ordered,admission=sha)
    ensure(g.get(root+'matrix.json')==enc(m) and size==66,'frozen matrix')
    lock={}
    for s,(cached,r) in checked.items():
        fix=r['repair'];i=fix['index'];tag='v02-fitfix%d-d28a'%i
        ensure(g.exists(g.ref(tag)+'accepted.json'),'fit pending')
        receipt=g.accepted(tag)
        ensure(set(receipt['proof'])==set(fix['ids']) and not set(cached)&set(fix['ids']),'partition')
        final=json.loads(g.get(root+'fit-final-%d.json'%i))
        ensure(set(final)==set(meta['inputs'][s]['tasks']) and not set(lock)&set(final),'fit keys')
        for u in cached:ensure(final[u]==cached[u],'fit reuse')
        for x in receipt['reports']:
            u=x['uid']
            ensure(final[u]==dict(key=g.ref(tag)+'episodes/'+u+'.bin',sha256=receipt['proof'][u],
                     **({'parts':x['parts']} if 'parts' in x else {})),'fit fix')
        lock.update(final)
    ensure(len(lock)==168,'fit closure')
    return meta,m,lock,sorted(pop,key=priority)

def graph(meta,m):
    order=m['order'];keep=set(order)
    archives={};batches={};route={}
    for part,entry in meta['routes'].items():
        ids=sorted(keep.intersection(entry['ids']))
        if not ids:continue
        tag='v02-arc'+part+'-d28a'
        archives[tag]=ids
        for s in ids:
            ensure(s not in route,'archive overlap')
            route[s]=tag
    ensure(set(route)==keep,'archive coverage')
    unique=set()
    for i,s in enumerate(order):
        for b,ids in enumerate(f.batches(meta['inputs'][s]['tasks'],m['batch'])):
            ensure(not unique.intersection(ids),'batch overlap')
            unique.update(ids)
            batches[f'v02-s{i:03d}b{b:02d}-d28a']=(s,route[s],ids)
    ensure(len(unique)==10704 and len(batches)==272,'run population')
    return archives,batches

class Pending(Exception):pass
class Pump:
    def __init__(self):
        self.live=set();self.checked=set();self.claimed=set()
        for page in g.s.get_paginator('list_objects_v2').paginate(Bucket=g.B,Prefix=g.base+'v02-',Delimiter='/'):
            for row in page.get('CommonPrefixes',[]):
                tag=row['Prefix'].split('/')[-2]
                if re.fullmatch(r'v02-(arc\d\d|s\d{3}b\d\d|score\d{3})-d28a(?:-r[12]|-check)?',tag):
                    self.claimed.add(tag)
        self.known={t.split('-d28a')[0]+'-d28a' for t in self.claimed}
        self.next_scan=0
        self.seen=set()
        self.ext=LIMIT
    def room(self):
        if len(self.live)>=LIMIT:return False
        if time.monotonic()>=self.next_scan:
            self.ext,self.seen=slots()
            ensure(self.seen<=self.claimed,'unregistered active session')
            self.next_scan=time.monotonic()+65
        return len(self.live|self.seen)+self.ext<LIMIT
    def step(self,tag,seconds,build):
        if tag in self.claimed:
            ensure(g.exists(g.ref(tag)+'spec.json'),'incomplete claim')
            try:status=g.inspect(tag,True)
            except ValueError as exc:
                if str(exc)=='terminal failure':self.live.discard(tag);self.seen.discard(tag)
                raise
            if not status:
                self.live.add(tag)
                raise Pending()
            self.live.discard(tag);self.seen.discard(tag)
            return g.accepted(tag)
        if not self.room():raise Pending()
        ensure(not g.s.list_objects_v2(Bucket=g.B,Prefix=g.ref(tag),MaxKeys=1)['KeyCount'],'unexpected claim')
        g.prefix=g.ref(tag);g.ttl=seconds+1500
        print('STAGE',tag,int(time.time()),flush=True)
        job=build()
        self.live.add(tag);self.claimed.add(tag)
        try:g.submit(tag,job,seconds,True)
        except RuntimeError as exc:
            if not str(exc).startswith('check exact remote slug before retry:'):raise
            print('CONFIRM_EXISTING_ONLY',tag,flush=True)
        raise Pending()
    def cycle(self,ready,op):
        for t in sorted(ready,key=lambda tag:tag not in self.known):
            if t not in self.known and not self.room():break
            try:op(t)
            except Pending:self.known.add(t)
            else:self.known.discard(t)
    def pause(self):
        print('CPU_ACTIVE',sorted(self.live),flush=True)
        time.sleep(35)


def drive(pump,meta,m,lock,ordered):
    root=g.ref(PLAN)
    arcs,batches=graph(meta,m)
    fronts={};done=set()
    need={s:set(v['tasks']) for s,v in meta['inputs'].items()}
    index={s:i for i,s in enumerate(m['order'])}
    def predict(tag):
        if tag in arcs:
            ids=arcs[tag]
            r=pump.step(tag,40500,lambda:f.front(meta,META,tag[7:9],ids))
            ensure(set(r['scenes'])==set(ids),'archive output')
            fronts[tag]=r['scenes']
            return
        s,ftag,ids=batches[tag]
        ensure(not set(ids).intersection(lock),'prediction overlap')
        result=f.run_batch(tag,ids,meta,META,s,ftag,fronts[ftag][s])
        ensure(set(result)==set(ids),'prediction output')
        lock.update(result)
        done.add(tag)
        if need[s]<=lock.keys():
            f.immutable(root+'checkpoints/%03d.json'%index[s],enc({u:lock[u] for u in need[s]}))
    # Re-attach archive dependencies first, before admitting any new work.
    pump.cycle([t for t in arcs if t in pump.known],predict)
    while len(done)<len(batches):
        ready={}
        for tag,(s,arc,ids) in batches.items():
            if tag not in done:ready.setdefault(tag if arc in fronts else arc,None)
        prev=len(fronts)+len(done)
        pump.cycle(ready,predict)
        if len(fronts)+len(done)==prev:pump.pause()
    ensure(set(lock)==set(matrix(meta['population'])) and len(lock)==10872,'frozen predictions')
    f.immutable(root+'predictions.json',enc(lock))
    jobs={'v02-score%03d-d28a'%i:s for i,s in enumerate(ordered)}
    scored={}
    def score(tag):
        s=jobs[tag];ids=need[s]
        r=pump.step(tag,40500,lambda:f.score(meta,META,s,lock))
        ensure(not ids.intersection(scored) and len(r['results'])==len(ids) and
               {a['uid'] for a in r['results']}==ids,'scoring')
        for x in r['results']:
            u=x['uid'];scored[u]=dict(key=g.ref(tag)+'scores/'+u+'.json',sha256=x['sha256'])
        del jobs[tag]
    while jobs:
        pump.cycle(list(jobs),score)
        if jobs:pump.pause()
    ensure(set(scored)==set(lock) and not pump.live,'score closure')
    f.immutable(root+'scoring.json',enc(scored))
    print('PREDICTIONS_AND_SCORES_PERSISTED',len(scored),flush=True)

def dispatch(suffix,positive):
    ensure(suffix=='d28a' and positive==admission.POSITIVE,'scope')
    meta,m,lock,ordered=prepare()
    revision=os.environ['OCAMO_OVERLAY']
    sha=digest(Path(__file__).read_bytes())
    ensure(re.fullmatch('[a-f0-9]{40}',revision) and sha==os.environ['OCAMO_OVERLAY_SHA'],'overlay')
    f.immutable(g.ref(PLAN)+'parallel-v1.json',enc(dict(base=BASE,overlay=revision,sha256=sha,
                limit=LIMIT,task_hash=m['task_hash'],workers='unchanged',scheduler='mac-d28a')))
    pump=Pump()
    f.step=pump.step
    drive(pump,meta,m,lock,ordered)

if __name__=='__main__':
    ensure(sys.platform=='darwin','Mac required')
    mac_d28a.run(dispatch,f.retry_reads,sys.argv[1:])

