"""Deterministic serial coordinator. Use a previously approved always-on control host.
No account credentials or Kaggle API calls in science workers. No paid resources.
"""
import os,sys,re,time,json,statistics,subprocess
from collections import Counter
from itertools import islice
from pathlib import Path
from functools import lru_cache
import gateway as g
from panel import matrix,key
from prepare_v import CAM
from cloudio import enc,digest,ensure

MANIFEST='4a2f0afe06b432f9176c1c3781f1b650ce4c307501ff1455fbfdedbab61620aa'
@lru_cache(None)
def archives():
    a=json.loads(g.get('projects/ocamo/nuscenes/full-v1/registry/'+MANIFEST+'.json',MANIFEST))
    rows={x['name']:x for x in a['archives'] if x['name'].startswith('v1.0-trainval')}
    ensure(len(rows)==11,'inventory')
    return rows
def parts():
    return {f'{i:02d}':archives()[f'v1.0-trainval{i:02d}_blobs.tgz'] for i in range(1,11)}
def immutable(k,b):
    if not g.exists(k):g.put(k,b)
    ensure(g.get(k)==b,'run drift')
def registered_K(p,i):
    """Two independently indexed development schemas in the pinned ABC registration."""
    tr=p['track'];tokens=tr['tokens'];is_val=i>=84
    ensure(len(tokens)==len(set(tokens))==40 and tr['camera'] in CAM,'track shape')
    ensure(p['i']==(i-84 if is_val else i) and tr['partition']==('validation' if is_val else 'train'),'split identity')
    if is_val:
        cameras=p['camera'];packets=p['packets']
        ensure(len(cameras)==len(packets)==40,'validation frames')
        ensure(all(c['camera']==tr['camera'] and c['token']==q['token']==t
                   for c,q,t in zip(cameras,packets,tokens)),'validation join')
        K=[c['intrinsics'] for c in cameras]
    else:K=p['K']
    import numpy as np
    a=np.asarray(K,dtype=float)
    ensure(a.shape==(40,3,3) and np.isfinite(a).all() and (a[:,[0,1],[0,1]]>0).all(),'intrinsics schema')
    return K
def registration(positive_sha):
    ensure(re.fullmatch('[0-9a-f]{64}',positive_sha),'positive digest')
    positive=g.base+'admission/'+positive_sha+'.json'
    ensure(g.exists(positive),'approved manifest missing')
    import admission
    ensure(positive_sha==admission.POSITIVE,'fixed approval')
    approved=json.loads(g.get(positive,positive_sha))
    admission.validate(approved)
    ensure(approved['registration']==g.abc and approved['control']==g.control_sha,'approval source')
    a=json.loads(g.get('projects/ocamo/sparse-geometric-response/ABC-v1.1/REGISTRATION_6ea8cb8933a1.json',g.abc))
    cfg=a['config']
    ensure(cfg['test_locked'] is True and cfg['fit']==list(range(72)) and cfg['inner']==list(range(72,84))
           and cfg['validation']==list(range(24)) and set(a['inputs'])==set(map(str,range(108))),'development only')
    legacy={};geometry={}
    for i in range(108):
        p,links=a['inputs'][str(i)];tr=p['track'];s=tr['scene'];c=tr['camera']
        split='fit' if i<72 else 'inner' if i<84 else 'validation'
        row=legacy.setdefault(s,dict(split=split,tokens=tr['tokens'],by_cam={}))
        ensure(row['split']==split and tr['tokens']==row['tokens'] and c not in row['by_cam'],'registration')
        o=links['geometry'];sha=o['sha256']
        ensure(sha and len(sha)==64,'registered geometry digest')
        if sha not in geometry:
            ensure(o['key'].startswith(g.archive+'objects/') and 'offset' in o and o['offset']>=0
                   and 0<o['bytes']<2**20,'geometry range')
            geometry[sha]=o
        row['by_cam'][c]=dict(geo_id=sha,K=registered_K(p,i))
    ensure(len(legacy)==18 and all(set(t['by_cam'])==set(CAM) for t in legacy.values()),'legacy')
    ensure(len(geometry)==18,'scene geometry')
    return positive,legacy,geometry
def metadata(positive_sha):
    positive,legacy,items=registration(positive_sha)
    geometry={sha:g.sign(o['key'],interval='bytes=%d-%d'%(o['offset'],o['offset']+o['bytes']-1),sha=sha)
              for sha,o in items.items()}
    m=archives()['v1.0-trainval_meta.tgz'];ensure(len(m['parts'])==1,'meta archive')
    names={k:g.sign(a['receipt'][:-5]+'.names',sha=a['members']['sha256']) for k,a in parts().items()}
    return dict(mode='metadata',positive=g.sign(positive,sha=positive_sha),legacy=legacy,geometry=geometry,names=names,
               meta=g.read(m['parts'][0]),routes={k:g.out('routes/'+k+'.json') for k in names},
               out=[{k:g.out(f'input/{i}/{k}.json') for k in ['anchors','truth']} for i in range(138)])
def front(meta,mtag,part,keep):
    p=parts()[part];route=meta['routes'][part]
    ensure(set(keep)<=set(route['ids']),'routing')
    return dict(mode='archive',archive=p['sha256'],parts=[g.read(v) for v in p['parts']],
               route=g.sign(g.ref(mtag)+'routes/'+part+'.json',sha=route['sha256']),keep=keep,
               dest={s:[g.out(f'front/{s}/{k}.bin') for k in range(7)] for s in keep},
               journal={s:g.out('front/'+s+'.json') for s in keep})
def input_ref(meta,mtag,s,field):
    x=meta['inputs'][s]
    return g.sign(g.ref(mtag)+f"input/{x['index']}/{field}.json",sha=x[field]['sha256'])
def predict(meta,mtag,s,f_tag,front_row,ids):
    samples=meta['inputs'][s]['tasks'];n=meta['population'][s]['frames']
    ensure(len(front_row)==7 and all(r['frames']==n for r in front_row),'front coverage')
    directory='front/' if f_tag in ('v02-front0-d28a','v02-front1-d28a') else f'front/{s}/'
    return dict(mode='run',n=n,anchors=input_ref(meta,mtag,s,'anchors'),
        front={str(k):g.sign(g.ref(f_tag)+directory+f'{k}.bin',sha=v['blob']['sha256']) for k,v in enumerate(front_row)},
        tasks=[dict(uid=u,camera=samples[u],out=g.out('episodes/'+u+'.bin'),journal=g.out('journal/'+u+'.json'),
                    pieces=[g.out('episodes/'+u+f'.bin.part{q:03d}') for q in range(48)]) for u in ids])
def score(meta,mtag,s,lock):
    items=meta['inputs'][s]['tasks']
    return dict(mode='score',n=meta['population'][s]['frames'],truth=input_ref(meta,mtag,s,'truth'),
            prediction_lock={u:lock[u]['sha256'] for u in items},
            tasks=[dict(uid=u,blob=g.read(lock[u]),result=g.out('scores/'+u+'.json')) for u in sorted(items)])
def transient(exc):
    """Restrict automatic recovery to transport errors and provider status lookup."""
    if isinstance(exc,(ConnectionError,TimeoutError,subprocess.TimeoutExpired)):return True
    if isinstance(exc,ValueError) and str(exc)=='Kaggle status':return True
    if type(exc).__module__.startswith('botocore.'):
        if type(exc).__name__ in {'EndpointConnectionError','ReadTimeoutError','ConnectTimeoutError',
                                  'ConnectionClosedError','ResponseStreamingError','HTTPClientError'}:return True
        return getattr(exc,'response',{}).get('ResponseMetadata',{}).get('HTTPStatusCode') in (408,429,500,502,503,504)
    return False

def retry_reads(label,operation):
    for i in range(100):
        try:return operation()
        except Exception as exc:
            if not transient(exc):raise
            if i==99:raise RuntimeError('transport retry budget exhausted') from exc
            delay=min(300,15*2**min(i,5))
            print('WAIT_NETWORK',label,i+1,type(exc).__name__,delay,flush=True)
            time.sleep(delay)

def step(tag,seconds,build):
    g.prefix=g.ref(tag);g.ttl=seconds+1500
    print('STAGE',tag,int(time.time()),flush=True)
    sent=False
    while True:
        active=retry_reads(tag,lambda:g.inspect(tag,True))
        if active:return retry_reads(tag,lambda:g.accepted(tag))
        if active is None:
            ensure(not sent,'missing claim after submission')
            job=build()
            # Only this call creates a provider job. Never retry the send itself.
            sent=True
            try:g.submit(tag,job,seconds,True)
            except RuntimeError as exc:
                if not str(exc).startswith('check exact remote slug before retry:'):raise
                print('CONFIRM_EXISTING_ONLY',tag,flush=True)
        time.sleep(55)

def batches(tasks,size):
    ordered=iter(sorted(tasks,key=lambda u:(tasks[u],u)))
    while batch:=list(islice(ordered,size)):yield batch
def capacity(stats):
    # Per-task wall includes persistence. Reserve slack for readback and cold start.
    slow=max(max(r['wall'] for r in x['reports']) for x in stats)
    ensure(slow>0,'benchmark resources')
    return min(84,3*max(1,int(27000/(2.5*slow))))
FIT_REV='aac4155bf10f5fc3eaac5926499ee68b2723248f'
def pressure_receipts(i):
    """Read the disjoint first-Fit sources and the independently replayed second Fit."""
    import fit_resume as fit
    def receipt(k):
        t=fit.tag(k)
        r=fit.prior(t,FIT_REV)
        spec=json.loads(g.get(g.ref(t)+'spec.json'))
        ensure(all(spec['modules'][k]==digest(v.encode()) for k,v in g.modules().items()
                   if k not in ('selftest.py',)),'Fit worker version')
        return r
    name='pressure1' if i else 'patch0'
    first=receipt(name)
    part=fit.refs(fit.tag(name),first['reports'])
    saved={} if i else fit.recovered()
    sources={**saved,**part}
    expected=fit.tasks(i)
    ensure(set(part)==set(expected)-set(saved) and len(sources)==84,'disjoint Fit journal')
    ensure(first['proof']=={u:x['sha256'] for u,x in part.items()},'pressure manifest')
    ensure(first['inputs']==digest(enc({u:expected[u] for u in part})),'pressure anchors')
    replay=receipt('audit'+str(i))
    ensure(replay['inputs']==digest(enc(expected)) and replay['proof']=={u:x['sha256'] for u,x in sources.items()},'replay identities')
    ensure(len(replay['reports'])==84 and all(sources[r['uid']]['trace']==r['trace'] for r in replay['reports']),'traces')
    # Use measured decode, write and replay costs conservatively, never impute missing timing.
    return sources,dict(inputs=replay['inputs'],proof=replay['proof'],reports=first['reports']+replay['reports'])
BASE_REV='e1976a37887e27a5e3a26a5794656b6671ff21f7'
BASE_REG='eddaf9e5d4942575b5af333b279a2fd4d0856e0b1bef12af2d0722baeafeeaf1'
META_SHA='01922e8c045149ee8ca312b1d3acfc1adcb57bb8f7f8577d5ec552f3fafaa52f'
META_SPEC='006cc00870418d09f71fb1b03e59fd611bed41da6f6b1a685f5fcb4c08a75c5e'
FIT_FORMAL=('35a10bc7bd11f09623c7cfbaf39176ee03ebf9a6f7ec42d22731f8fb3cd23a30',
            'a0f248bb73997b6e673686a285c529d3d718634c26f79106eeeca4a4f3daf874')
def continued_metadata(root,signed,mtag):
    path=root+'registration.json'
    if not g.exists(path) or g.get(path)==enc(signed):
        immutable(path,enc(signed))
        return step(mtag,7200,lambda:metadata(signed['positive_sha']))
    old=json.loads(g.get(path,BASE_REG))
    ensure(old['revision']==BASE_REV and all(old[k]==signed[k] for k in
           ('positive_sha','registry','abc','modules','coverage')),'scientific revision changed')
    p=g.ref(mtag)
    ack=json.loads(g.get(p+'accepted.json'))
    ensure(ack['revision']==BASE_REV and ack['provider']=='COMPLETE' and ack['retired'] and
           ack['receipt']==META_SHA and not g.exists(p+'temporary.grant'),'old metadata not closed')
    spec=json.loads(g.get(p+'spec.json',META_SPEC))
    ensure(spec['tag']==mtag and spec['parent']==BASE_REV and spec['modules']==signed['modules'],'metadata version')
    meta=json.loads(g.get(p+'receipt.json',META_SHA))
    ensure(meta['spec']==META_SPEC,'metadata receipt binding')
    immutable(root+'continuation.json',enc(dict(signed,previous=BASE_REG,metadata=META_SHA)))
    return meta

def changed_inputs(original,current):
    ensure(set(original)==set(current),'Fit input keys')
    repair=[]
    for uid,row in original.items():
        other=current[uid]
        if enc(row)==enc(other):continue
        # Reject identity or packet drift. Any matrix difference requires a new prediction.
        candidate=dict(row,anchor=dict(row['anchor'],X=other['anchor']['X']))
        ensure(enc(candidate)==enc(other),'Fit input outside X changed')
        repair.append(uid)
    return sorted(repair)

def resolve_fit(i,entry,old_hash):
    import fit_resume as fit
    expected=fit.tasks(i)
    ensure(digest(enc(expected))==old_hash,'original Fit input')
    ensure(entry['anchors']['sha256']==FIT_FORMAL[i],'unexpected formal anchors')
    path=g.ref('v02-meta-d28a')+'input/%d/anchors.json'%entry['index']
    actual=json.loads(g.get(path,FIT_FORMAL[i]))
    ensure(digest(enc(actual))==FIT_FORMAL[i],'canonical anchors')
    repair=changed_inputs(expected,actual)
    ensure(len(repair)==(24,27)[i],'changed Fit count')
    tag='v02-front%d-d28a'%i
    front=fit.prior(tag,FIT_REV if i else fit.BASE)
    ensure(front['old_compared'] and len(front['blobs'])==7 and all(v['count']==40 for v in front['blobs']),'Fit cache')
    return dict(index=i,ids=repair,tag=tag,front=[dict(blob=x['blob'],frames=40) for x in front['blobs']])

def approved_reuse(meta,suffix):
    ensure(suffix=='d28a','fixed study')
    checked={}
    for i in range(2):
        loc,r=pressure_receipts(i)
        match=[s for s,x in meta['inputs'].items() if set(x['tasks'])==set(r['proof'])]
        ensure(len(match)==1 and meta['population'][match[0]]['split']=='fit','fit only')
        entry=meta['inputs'][match[0]]
        if r['inputs']!=entry['anchors']['sha256']:
            change=resolve_fit(i,entry,r['inputs'])
            loc={u:v for u,v in loc.items() if u not in change['ids']}
            r=dict(r,proof={u:r['proof'][u] for u in loc},repair=change)
        checked[match[0]]=(loc,r)
    ensure(len(checked)==2,'independent')
    return checked
def recover(tag,ids,n):
    """Only for terminal infrastructure failures. Never infer success from object names."""
    from handoff import terminal
    p=g.ref(tag)
    ensure(terminal(tag) in ('ERROR','CANCELLED','CANCELED'),'terminal exception')
    spec=json.loads(g.get(p+'spec.json'))
    ensure(spec['scope']=='run' and spec['parent']==os.environ['OCAMO_REVISION'],'scope')
    expected=json.loads(g.get(p+'expected.json',spec['expected']))
    ensure(set(expected['episodes'])==set(ids) and expected['n']==n,'frozen retry')
    if g.exists(p+'heartbeat.json'):
        last=json.loads(g.get(p+'heartbeat.json'))
        if last.get('phase')=='failed':
            ensure(last.get('kind') in ('OSError','TimeoutError','ConnectionError'),'scientific failure')
    if g.exists(p+'temporary.grant'):
        g.s.delete_object(Bucket=g.B,Key=p+'temporary.grant')
        ensure(not g.exists(p+'temporary.grant'),'grant')
    accepted={}
    for u in ids:
        path=p+'journal/'+u+'.json'
        if not g.exists(path):continue
        raw=g.get(path);j=json.loads(raw)
        ensure(j['spec']==digest(enc(spec)) and j['uid']==u and j['states']==8*n,'partial journal')
        obj=p+'episodes/'+u+'.bin'
        if 'parts' in j:
            desc=json.loads(g.get(obj,j['index']['sha256']))
            ensure(all(desc[z]==j[z] for z in ('bytes','parts','sha256')),'partial descriptor')
            ensure(sum(x['bytes'] for x in j['parts'])==j['bytes'] and all(
                g.s.head_object(Bucket=g.B,Key=obj+f'.part{i:03d}')['ContentLength']==p['bytes']
                for i,p in enumerate(j['parts'])),'partial parts')
        else:ensure(g.s.head_object(Bucket=g.B,Key=obj)['ContentLength']==j['bytes'],'partial object')
        # The child wrote its durable journal only after read-after-write and restore.
        # Full reverse-order independent GET is required a second time before scoring.
        accepted[u]=dict(key=obj,sha256=j['sha256'],trace=j['trace'],journal=digest(raw),**{k:j[k] for k in ('parts',) if k in j})
    immutable(p+'partial.json',enc(accepted))
    return accepted

def run_batch(tag,ids,meta,mtag,s,ftag,front_row):
    recovered={};n=meta['population'][s]['frames']
    for attempt in range(3):
        current=tag if not attempt else tag+f'-r{attempt}'
        pending=[u for u in ids if u not in recovered]
        if not pending:break
        partial=g.ref(current)+'partial.json'
        if g.exists(partial):
            prev=json.loads(g.get(partial))
            ensure(set(prev)<=set(pending),'partial mismatch')
            recovered.update(prev);continue
        try:
            report=step(current,40500,lambda:predict(meta,mtag,s,ftag,front_row,pending))
        except ValueError as e:
            if str(e)!='terminal failure':raise
            recovered.update(recover(current,pending,n))
            time.sleep(15*(2**attempt))
            continue
        ensure(set(report['proof'])==set(pending),'missing predictions')
        layouts={v['uid']:v['parts'] for v in report.get('reports',[]) if 'parts' in v}
        recovered.update({u:dict(key=g.ref(current)+'episodes/'+u+'.bin',sha256=h,
                       **({'parts':layouts[u]} if u in layouts else {})) for u,h in report['proof'].items()})
        break
    ensure(set(recovered)==set(ids),'expired retry budget')
    # Scoring may see only validated data. Recover partial artifacts via a separate
    # blind replay session; no extra optimizer jobs for complete batches.
    partials={u:x for u,x in recovered.items() if 'journal' in x}
    if partials:
        def build():
            job=predict(meta,mtag,s,ftag,front_row,list(partials))
            job['mode']='replay';job['resume']=True
            for t in job['tasks']:
                prev=partials[t['uid']]
                t.pop('out');t.pop('pieces',None)
                t.update(trace=prev['trace'],blob=g.read(prev))
            return job
        proof=step(tag+'-check',40500,build)['proof']
        ensure(proof=={u:x['sha256'] for u,x in partials.items()},'partial replay')
    return recovered

COVERAGE_RECEIPT='3a5c726eec9a5741b94cbf2245e573209192b952f496b66d60193166f0a32e5e'
COVERAGE_REV='7457e1c3cf3ee3da534baf23e10488bf73b01907'
def coverage(positive_sha):
    from inventory_host import TAG,validate
    p=g.ref(TAG)
    ack=json.loads(g.get(p+'accepted.json'))
    ensure(ack['retired'] and ack['provider']=='COMPLETE' and ack['revision']==COVERAGE_REV and
           ack['receipt']==COVERAGE_RECEIPT and not g.exists(p+'temporary.grant'),'coverage closure')
    r=json.loads(g.get(p+'receipt.json',COVERAGE_RECEIPT))
    validate(r)
    spec=json.loads(g.get(p+'spec.json',r['spec']))
    ensure(spec['tag']==TAG and spec['scope']=='coverage' and spec['parent']==COVERAGE_REV and
           r['positive']==positive_sha,'verified metadata preflight')
    return r

def match_coverage(proof,meta,plan):
    pop=meta['population']
    ensure(digest(enc(pop))==proof['population'] and digest(enc(plan))==proof['matrix'],'scene or matrix drift')
    route={}
    for archive,entry in meta['routes'].items():
        for uid in entry['ids']:
            ensure(uid not in route,'duplicate scene route')
            route[uid]=archive
    ensure(set(route)==set(pop) and digest(enc(route))==proof['routing'],'archive route drift')
    ensure(sum(v['frames'] for v in pop.values())==proof['frames'] and
           8*sum(v[-1] for v in plan.values())==proof['states'],'coverage size')

def dispatch(suffix,positive_sha):
    ensure(re.fullmatch('[a-z0-9]{2,10}',suffix),'run suffix')
    ensure(re.fullmatch('[0-9a-f]{40}',os.environ['OCAMO_REVISION']),'revision')
    g.connect()
    signed=dict(revision=os.environ['OCAMO_REVISION'],positive_sha=positive_sha,registry=MANIFEST,abc=g.abc,
                controller=digest(Path(__file__).read_bytes()),modules={k:digest(v.encode()) for k,v in g.modules().items()})
    root=g.ref('v02-plan-'+suffix)
    ensure(suffix=='d28a','study identity')
    proof=coverage(positive_sha)
    signed['coverage']=COVERAGE_RECEIPT
    for i in range(2):pressure_receipts(i)
    mtag='v02-meta-'+suffix
    meta=continued_metadata(root,signed,mtag)
    pop=meta['population'];plan=matrix(pop)
    match_coverage(proof,meta,plan)
    ensure(len(pop)==138 and len(plan)==meta['events']==10872,'size')
    ensure(len({v['log'] for v in pop.values() if v['split']=='extension'})==meta['new_logs'],'logs')
    for s in pop:
        ensure(all(plan[u][:2]==(s,CAM[k]) for u,k in meta['inputs'][s]['tasks'].items()),'camera join')
    checked=approved_reuse(meta,suffix)
    size=capacity([r for p,r in checked.values()])
    inventory={};lock={}
    def add(tag,r,expected):
        ensure(set(r['proof'])==set(expected) and not set(expected)&set(lock),'duplicate')
        ensure(set(tag)==set(expected) and all(tag[u]['sha256']==r['proof'][u] for u in expected),'reused digests')
        lock.update(tag)
    fixes={}
    for s,(p,r) in checked.items():
        pending=r.get('repair',{}).get('ids',[])
        add(p,r,set(meta['inputs'][s]['tasks'])-set(pending))
        if pending:fixes[s]=r['repair']
    def priority(s):return (['fit','inner','validation','extension'].index(pop[s]['split']),s)
    ordered=sorted(set(pop)-set(checked),key=priority)
    immutable(root+'matrix.json',enc(dict(task_hash=digest(enc(plan)),frames=sum(v[-1] for v in plan.values()),
          scenes=len(pop),logs=meta['new_logs'],batch=size,order=ordered,admission=positive_sha)))
    if fixes:
        immutable(root+'fit-partition.json',enc({s:dict(reuse=sorted(checked[s][0]),recompute=v['ids'],
                  formal_inputs=meta['inputs'][s]['anchors']['sha256'],fit_inputs=checked[s][1]['inputs']) for s,v in fixes.items()}))
        for s,v in fixes.items():
            ids=v['ids']
            ensure(0<len(ids)<=size and not set(ids)&set(lock),'Fit repair bounds')
            tag='v02-fitfix%d-'%v['index']+suffix
            lock.update(run_batch(tag,ids,meta,mtag,s,v['tag'],v['front']))
            immutable(root+'fit-final-%d.json'%v['index'],enc({u:lock[u] for u in meta['inputs'][s]['tasks']}))
    for i,s in enumerate(ordered):
        if s not in inventory:
            part,=[k for k,v in meta['routes'].items() if s in v['ids']]
            ids=sorted(set(meta['routes'][part]['ids'])-set(checked))
            tag='v02-arc'+part+'-'+suffix
            rows=step(tag,40500,lambda:front(meta,mtag,part,ids))
            ensure(set(rows['scenes'])==set(ids),'archive output')
            for u,values in rows['scenes'].items():inventory[u]=(tag,values)
        ftag,front_row=inventory[s]
        for b,ids in enumerate(batches(meta['inputs'][s]['tasks'],size)):
            tag=f'v02-s{i:03d}b{b:02d}-'+suffix
            ensure(not set(ids)&set(lock),'duplicate tasks')
            lock.update(run_batch(tag,ids,meta,mtag,s,ftag,front_row))
        immutable(root+f'checkpoints/{i:03d}.json',enc({u:lock[u] for u in meta['inputs'][s]['tasks']}))
    ensure(set(lock)==set(plan),'all predictions')
    immutable(root+'predictions.json',enc(lock))
    scored={}
    for i,s in enumerate(sorted(pop,key=priority)):
        tag=f'v02-score{i:03d}-'+suffix
        r=step(tag,40500,lambda:score(meta,mtag,s,lock))
        ids=set(meta['inputs'][s]['tasks'])
        ensure(len(r['results'])==len(ids) and {a['uid'] for a in r['results']}==ids,'scoring')
        for x in r['results']:scored[x['uid']]=dict(key=g.ref(tag)+'scores/'+x['uid']+'.json',sha256=x['sha256'])
    ensure(set(scored)==set(plan),'scored')
    immutable(root+'scoring.json',enc(scored))
    print('PREDICTIONS_AND_SCORES_PERSISTED',len(scored))
if __name__=='__main__':
    if sys.platform=='darwin':
        import mac_d28a
        mac_d28a.run(dispatch,retry_reads,sys.argv[1:])
    else:dispatch(*sys.argv[1:])
