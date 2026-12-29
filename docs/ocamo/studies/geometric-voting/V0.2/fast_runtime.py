"""Bounded pipelining, resource counters and an isolated blind performance gate."""
import os,time,json,resource,multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from cloudio import digest,ensure,enc,fetch,persist,progress

def usage():
    out={}
    for k in ['cpu.max','memory.max','memory.peak','cpu.stat','memory.events']:
        p=Path('/sys/fs/cgroup')/k
        if p.is_file():
            try:out[k]=p.read_text()[:640].strip()
            except OSError:pass
    return out

def fronts(job,keep,route,path,elapsed,wall):
    from private_worker import extract,pack,unpack,encode,version
    done={};jobs=0;blocked=0.;writing=0.
    def write(rows,dest):
        start=time.monotonic()
        b=pack(rows)
        ensure(encode(unpack(b))==encode(rows),'front codec')
        row=dict(blob=persist(dest,b),frames=len(rows))
        return row,time.monotonic()-start
    # Fork before the first upload thread starts. Wait for channel k-1 only
    # after extraction of channel k. Never publish a partial scene journal.
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool,ThreadPoolExecutor(1) as io:
        for s in keep:
            done[s]=[];pending=None
            for k in range(8):
                if k<7:
                    items=[(k,path(s,k,t).read_bytes()) for t in range(len(route[s][k]))]
                    rows=list(pool.map(extract,items))
                    del items
                if pending is not None:
                    start=time.monotonic();row,cost=pending.result()
                    blocked+=time.monotonic()-start;writing+=cost
                    done[s].append(row)
                if k<7:
                    pending=io.submit(write,rows,job['dest'][s][k])
                    jobs+=1
                    del rows
                if k:
                    progress(job,'archive-front',scene=len(done),channel=k-1,seconds=time.monotonic()-wall)
            ensure(len(done[s])==7,'channel closure')
            persist(job['journal'][s],enc(done[s]))
    return dict(scenes=done,version=version(),stream=elapsed,wall=time.monotonic()-wall,
                pipeline=dict(channels=jobs,writer=writing,waiting=blocked,workers=4),resources=usage())

def benchmark(item):
    import private_worker as w
    from unittest.mock import patch
    task,paths=item
    def verify_disk(t,b):
        return dict(bytes=len(b),sha256=digest(b))
    with patch.object(w,'save_episode',verify_disk):
        r=w.solve((task,paths,'run'))
    return {k:r[k] for k in ('uid','sha256','states','trace','bytes','wall','peak','cpu','reuse')}

def verify(job):
    import private_worker as w
    import tempfile
    w.engine.setup();w.queries.setup()
    info=json.loads(fetch(job['anchors']))
    start=time.monotonic();before=usage()
    checks=[]
    ensure(len(job['tasks'])==4 and 'truth' not in job,'blind gate')
    with tempfile.TemporaryDirectory() as d:
        def load(k):
            item=job['front'][k]
            b=fetch(item);p=Path(d)/k;p.write_bytes(b)
            return k,(str(p),digest(b))
        with ThreadPoolExecutor(3) as ex:paths=dict(ex.map(load,job['front']))
        def data(t):
            u=t['uid'];record=info[u]
            ensure(t['camera']==record['camera'],'gate input')
            return dict(uid=u,**record),[paths['6'],paths[str(t['camera'])]]
        with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:
            work=[pool.submit(benchmark,data(t)) for t in job['tasks']]
            for task,fut in zip(job['tasks'],work):
                row=fut.result()
                ensure(row['states']==8*job['n'] and all(task[k]==row[k] for k in ('uid','sha256','bytes','trace')),
                       'real replay drift')
                checks.append(row)
                progress(job,'verified',done=len(checks),total=4,seconds=time.monotonic()-start)
    ensure(sum(x['reuse']['reuse'] for x in checks)>0,'no overlap')
    return dict(checks=checks,wall=time.monotonic()-start,before=before,after=usage(),version=w.version())
