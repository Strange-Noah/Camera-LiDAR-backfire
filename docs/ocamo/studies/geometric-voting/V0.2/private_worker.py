"""Kaggle CPU only. The blind solver never receives links, clean poses or condition labels."""
from cloudio import digest,enc,ensure,progress,fetch,persist,ThreadPoolExecutor
from bench import encode,decode
from time import monotonic
import numpy as np
import pyarrow as pa
import json,resource,tempfile,os,sys,platform,subprocess
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
from functools import lru_cache
from pathlib import Path
from frontjob import version,read as read_old
from supplement import image_plus,lidar_plus
from solver import episode,audit
import engine,queries,weak_reference as ref
from collections import Counter

def pack(data):
    z=encode(data)
    return len(z).to_bytes(8,'little')+pa.compress(z,codec='zstd',asbytes=True)
def unpack(b):
    return decode(pa.decompress(b[8:],decompressed_size=int.from_bytes(b[:8],'little'),codec='zstd',asbytes=True))
def extract(item):
    k,b=item
    v=(lidar_plus if k==6 else image_plus)(b);v['source_sha']=digest(b)
    return v
def same(a,b):
    if type(a) in [list,tuple] and type(b) in [list,tuple]:
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return np.array_equal(a,b)
def front(job):
    wall=monotonic();summary=[]
    with ProcessPoolExecutor(3,mp_context=mp.get_context('fork')) as cpu, ThreadPoolExecutor(8) as net:
        for k,src in enumerate(job['sources']):
            ensure(len(src)==job['n'],'frames')
            begin=monotonic()
            blobs=list(net.map(fetch,src))
            results=list(cpu.map(extract,[(k,b) for b in blobs]))
            if 'old' in job:
                prev=read_old(fetch(job['old'][k]))
                ensure(len(prev)==len(results),'front length')
                for a,b in zip(prev,results):
                    for name in a:ensure(same(a[name],b[name]),'front drift '+name)
            b=pack(results)
            ensure(encode(unpack(b))==encode(results),'front codec')
            receipt=persist(job['dest'][k],b)
            summary.append(dict(blob=receipt,seconds=monotonic()-begin,count=len(results),
                sizes=[[len(r['ends']),len(r['point'])] if k==6 else [len(r['lines']),len(r['short']),len(r['arcs'])] for r in results]))
            progress(job,'front',channels=len(summary),frames=job['n'],seconds=monotonic()-wall)
            del b,results,blobs
    return dict(blobs=summary,version=version(),old_compared='old' in job,wall=monotonic()-wall)

def records(blob):
    offset=0
    while offset<len(blob):
        n=int.from_bytes(blob[offset:offset+8],'little');offset+=8
        ensure(8<=n<=len(blob)-offset,'record')
        yield unpack(blob[offset:offset+n]);offset+=n
    ensure(offset==len(blob),'size')
def encode_record(z):
    b=pack(z)
    return len(b).to_bytes(8,'little')+b
@lru_cache(maxsize=2)
def frontend(path,sha):
    b=Path(path).read_bytes();ensure(digest(b)==sha,'local input')
    return unpack(b)

def read_episode(src):
    if src[2]!='pieces':return fetch(src)
    refs,sha,_=src
    out=bytearray()
    for x in refs:out.extend(fetch(x))
    ensure(digest(out)==sha,'payload digest')
    return out

def save_episode(task,b,block=16<<20):
    if 'pieces' not in task:return persist(task['out'],b)
    slots=task['pieces']
    block=max(block,(len(b)+len(slots)-1)//len(slots))
    sections=[]
    for i,start in enumerate(range(0,len(b),block)):
        sections.append(persist(slots[i],b[start:start+block]))
    descriptor=dict(bytes=len(b),sha256=digest(b),parts=sections)
    index=persist(task['out'],enc(descriptor))
    return dict(**descriptor,index=index)

def solve(item):
    task,paths,mode=item;t0=monotonic()
    scan,images=[frontend(*x) for x in paths]
    n=len(scan)
    ensure(n in (39,40,41) and len(images)==n,'coverage')
    trace=[];sizes=[];counter=Counter();checks=[];data=[];dur=[]
    if mode=='replay':
        blob=read_episode(task['blob']);proof=audit(records(blob),n)
        compare=records(blob)
    if 'legacy' in task:
        from bench import frames
        legacy=frames(fetch(task['legacy']))
    for t,(z,tm) in enumerate(episode(scan,images,task['anchor'],task['observation'])):
        if 'legacy' in task:
            old=next(legacy)
            ensure(np.array_equal(old['U'],z['old']['pool']),'V3 proposals')
            ensure(encode(old['states']['V3'])==encode(z['states']['R']),'V3 decision')
        if mode=='replay':
            reconstructed=next(compare)
            ensure(encode(reconstructed)==encode(z),'exact vote replay')
        for a,v in z['states'].items():counter[a+'.'+v['reason']]+=1
        start=monotonic()
        if mode!='replay':data.append(encode_record(z))
        trace.append(digest(encode(z['states'])))
        dur.append([*tm.tolist(),monotonic()-start])
        sizes.append([len(z['U']),len(z['weak']),len(z['old']['pool']),len(z['expanded']['pool']),
                      sum(len(a['canny']) for a in z['raw'])])
    if mode!='replay':
        blob=b''.join(data);data.clear();proof=audit(records(blob),n)
        p=save_episode(task,blob)
    else:p=dict(sha256=digest(blob),bytes=len(blob))
    return dict(**p,uid=task['uid'],states=proof,frames=n,trace=digest(enc(trace)),duration=dur,
                counts=sizes,reasons=dict(counter),wall=monotonic()-t0,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def collect(job,futures,wall):
    """Drain all completions even on failure. Never accept an incomplete shard."""
    reports=[];failures=[];fatal=None
    index={t['uid']:j for j,t in enumerate(job['tasks'])}
    def record(t,e):
        nonlocal fatal
        # Never include arbitrary exception text, raw IDs or temporary links in the heartbeat.
        details=('V3 proposals','V3 decision','previous session','worker','readback',
                 'hash','assignment input','matching','control collision','cluster','exact vote replay')
        why=str(e) if type(e) is ValueError and str(e) in details else type(e).__name__
        failures.append([index[t['uid']],why])
        if fatal is None or (isinstance(fatal,(OSError,TimeoutError,ConnectionError))
                              and not isinstance(e,(OSError,TimeoutError,ConnectionError))):
            fatal=e
    for f in as_completed(futures):
        t=futures[f]
        try:
            r=f.result()
            ensure(r['uid']==t['uid'] and r['states']==job['n']*8,'worker')
            if job['mode']=='replay':
                ensure(r['trace']==t['trace'] and r['sha256']==t['blob'][1],'previous session')
            r['spec']=job['spec']
            journal=persist(t['journal'],enc(r))
            reports.append(dict(uid=r['uid'],sha256=r['sha256'],states=r['states'],trace=r['trace'],bytes=r['bytes'],
                                wall=r['wall'],peak=r['peak'],journal=journal,**{k:r[k] for k in ['parts','index'] if k in r}))
        except Exception as exc:
            record(t,exc)
        try:
            progress(job,'draining' if failures else 'journal',done=len(reports),total=len(futures),
                     failures=failures.copy(),wall=monotonic()-wall,bytes=sum(v['bytes'] for v in reports),
                     peak=max((v['peak'] for v in reports),default=0))
        except Exception as exc:
            record(t,exc)
    if fatal is not None:raise fatal
    ensure(len(reports)==len(job['tasks']),'partial shard')
    return reports

def work(job):
    engine.setup();queries.setup()
    if job['mode']=='run' or job.get('resume'):
        info=json.loads(fetch(job['anchors']))
        for t in job['tasks']:
            ensure(t['camera']==info[t['uid']]['camera'],'camera')
            t.update(info[t['uid']])
    tasks=job['tasks'];wall=monotonic()
    ensure(len({x['uid'] for x in tasks})==len(tasks)>0,'duplicate')
    with tempfile.TemporaryDirectory() as d:
        def load(k):
            item=job['front'][k];p=Path(d)/str(k)
            b=fetch(item);p.write_bytes(b)
            return str(p),digest(b)
        with ThreadPoolExecutor(4) as ex:paths=dict(zip(job['front'],ex.map(load,job['front'])))
        with ProcessPoolExecutor(3,mp_context=mp.get_context('fork')) as pool:
            futures={pool.submit(solve,(t,[paths['6'],paths[str(t['camera'])]],job['mode'])):t for t in tasks}
            reports=collect(job,futures,wall)
    # Independent consumer, reverse order. No dependence on process-local arrays.
    proof={}
    for t in reversed(tasks):
        rec=next(v for v in reports if v['uid']==t['uid'])
        if job['mode']=='replay':b=read_episode(t['blob'])
        elif 'parts' in rec:
            b=read_episode([[[url[1][0],part['sha256'],''] for url,part in zip(t['pieces'],rec['parts'])],rec['sha256'],'pieces'])
        else:b=fetch(t['out'][1])
        ensure(digest(b)==rec['sha256'] and audit(records(b),job['n'])==rec['states'],'readback')
        proof[t['uid']]=rec['sha256']
    return dict(version=version(),reports=reports,proof=proof,wall=monotonic()-wall,
                inputs=digest(enc({t['uid']:dict(camera=t['camera'],anchor=t['anchor'],observation=t['observation']) for t in tasks})),
                compiler=subprocess.check_output(['c++','--version'],text=True).splitlines()[0])
def run(job):
    from cloudio import fault
    try:
        ensure(not any(os.path.exists('/dev/nvidia'+str(i)) for i in range(8)),'CPU only')
        progress(job,'start',version=version())
        if job['mode']=='front':r=front(job)
        elif job['mode'] in ('pressure','run','replay'):r=work(job)
        elif job['mode']=='probe':
            import selftest,panel
            panel.test();selftest.geometry();selftest.matching();selftest.test_engine()
            r=dict(version=version(),smoke=True)
        elif job['mode']=='restore':
            import salvage
            r=salvage.verify(job)
        elif job['mode']=='archive':
            import archive_cpu
            r=archive_cpu.prepare(job)
        elif job['mode']=='metadata':
            import population
            r=population.prepare(job)
        elif job['mode']=='score':
            import judge
            r=judge.execute(job)
        else:raise ValueError('unknown mode')
        r['spec']=job['spec']
        check=persist(job['receipt'],enc(r));progress(job,'ok',**check)
    except BaseException as e:
        fault(job,e)
        raise RuntimeError('sanitized private CPU failure') from None
