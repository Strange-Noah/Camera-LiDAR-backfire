"""CPU-only pressure. One independent 40-frame episode per payload.
A row stores the new exact responses and references prior rows by byte-exact rotations.
"""
import resource,time,os,json,traceback,shutil
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
from pathlib import Path
from collections import Counter
from functools import lru_cache
from engine import *
from cloudio import fetch,persist,progress,ThreadPoolExecutor
from time import perf_counter as now
import qa
def encode(obj):
    buf=[]
    def conv(v):
        if isinstance(v,np.ndarray):
            ensure(not v.dtype.hasobject,'object')
            buf.append(v.tobytes())
            return {'@':v.dtype.str,'shape':v.shape,'n':v.nbytes}
        if isinstance(v,dict):return {str(k):conv(a) for k,a in v.items()}
        if isinstance(v,(tuple,list)):return [conv(a) for a in v]
        if isinstance(v,np.generic):return v.item()
        return v
    h=json.dumps(conv(obj),allow_nan=False,separators=(',',':')).encode()
    return b''.join([len(h).to_bytes(8,'little'),h,*buf])
def decode(b):
    p=int.from_bytes(b[:8],'little')+8
    def read(v):
        nonlocal p
        if isinstance(v,list):return [read(a) for a in v]
        if not isinstance(v,dict):return v
        if '@' not in v:return {k:read(a) for k,a in v.items()}
        n=v['n'];q=np.frombuffer(b[p:p+n],dtype=v['@']).reshape(v['shape']);p+=n
        return q
    obj=read(json.loads(b[8:p]));ensure(p==len(b),'payload length')
    return obj
def parquet(rows):
    import pyarrow as pa,pyarrow.parquet as pq
    tab=pa.table({'frame':list(range(40)),'v01':rows})
    sink=pa.BufferOutputStream()
    pq.write_table(tab,sink,compression='zstd',compression_level=3,row_group_size=4,use_dictionary=False,write_statistics=False)
    return sink.getvalue().to_pybytes()
def frames(b):
    import pyarrow as pa,pyarrow.parquet as pq
    j=0
    for batch in pq.ParquetFile(pa.BufferReader(b)).iter_batches(batch_size=4,use_threads=False):
        for t,row in zip(*[a.to_pylist() for a in batch.columns]):
            ensure(t==j,'frame');j+=1
            yield decode(row)
    ensure(j==40,'frames')
class Ledger:
    def __init__(self):self.by={}
    def access(self,f,U,read=None):
        # Unique within a single observation and anchor. All votes stay float64.
        keys,rows=self.by.setdefault(f.t,({},[]))
        missing=[];indices=[]
        for h,u in enumerate(U):
            k=u.tobytes()
            if k not in keys:
                keys[k]=len(keys);missing.append(h)
            indices.append(keys[k])
        saved=None
        if missing:
            if read is not None:
                saved=read['added'];ensure(saved is not None,'missing new votes')
            else:saved=obs(f,U[missing])
            st,s,e=saved
            ensure(len(st)==len(s)==len(missing),'votes')
            cuts=np.searchsorted(e[:,0],np.arange(len(st)+1))
            rows.extend((st[j],s[j],e[cuts[j]:cuts[j+1],1:]) for j in range(len(st)))
        idx=np.asarray(indices,dtype='i4')
        if read is not None:
            ensure(np.array_equal(read['ids'],idx) and (read['added'] is None)==(not missing),'key reuse')
        z=dict(ids=idx,added=saved)
        if len(missing)==len(U):return z,saved
        a,b,c=zip(*(rows[k] for k in indices))
        el=np.empty((sum(map(len,c)),10))
        el[:,0]=np.repeat(np.arange(len(c)),[len(x) for x in c]);el[:,1:]=np.concatenate(c)
        return z,(np.stack(a),np.stack(b),el)
def subset(v):return {k:getattr(v,k) for k in ['idx','sg','slots','pairs','allranks','fixed']}
def window(vs,t):return vs[max(0,t-4):t+1]
def geometry(laser,pic,anchor):
    X=np.array(anchor['X'])
    p=anchor['packet']
    ensure(len(laser)==len(pic)==len(p)==40,'coverage')
    ensure(set(anchor)=={'X','packet'},'labels')
    return [View(t,l,a,K,np.array(M),X) for t,(l,a,(K,M,tc,tl)) in enumerate(zip(laser,pic,p))]
def produce(vs,anchor):
    led=Ledger();prev=new_state();rows=[];times=[];counts=[];reason=Counter()
    for t in range(40):
        start=now();w=window(vs,t)
        led.by.pop(t-5,None)
        U,k,local,cross=hypotheses(w)
        p=now()
        items,T=zip(*(led.access(f,U) for f in w))
        m=now()
        z=decide(w,U,k,T);publish(z,prev)
        if not t:
            ensure(encode(z['V2'])==encode(z['V3']),'initial window')
        for mode,state in z.items():
            reason[mode+'.'+state['reason']]+=1
        q=now()
        counts.append([len(U),len(w)*len(U),sum(len(a['added'][0]) for a in items if a['added'] is not None),
            sum(len(b[2]) for b in T),sum(int(np.maximum(b[0][:,:,0],0).sum()) for b in T),w[-1].S,len(w[-1].m)])
        rows.append(encode(dict(t=t,anchor=anchor if t==0 else None,source=subset(w[-1]),
            U=U,k=k,local=local,cross=cross,tallies=items,states=z)))
        times.append([p-start,m-p,q-m,now()-q,now()-start])
    return rows,dict(times=times,counts=counts,reason=dict(reason))
def validate(a,b):
    ensure(len(a)==len(b)==3 and all(np.array_equal(x,y) for x,y in zip(a,b)),'edge replay')
def negative():
    f=qa.toy()(dup=True)
    U=exp(np.array([[0.,0.,0.],[.01,0.,0.]]))
    t=obs(f,U);x,y,e=t
    j=next(i for i,r in enumerate(e) if int(r[3])&1 and not int(r[3])&4)
    bad=[(x[:-1],y,e),(x,y,np.vstack([e,e[0]])),(x,y,np.delete(e,j,0)),(x[::-1],y,e)]
    n=0
    for z in bad:
        try:validate(t,z)
        except ValueError:n+=1
    ensure(n==len(bad),'negative')
    raw=Ledger().access(f,U)[0]
    raw['ids']=raw['ids'][::-1]
    try:Ledger().access(f,U,raw)
    except ValueError:n+=1
    ensure(n==5,'reuse')
    return n
def replay(b,laser,pic,full=False):
    prev=new_state();led=Ledger();check=0;matches=0;undo=0
    for t,row in enumerate(frames(b)):
        if not t:vs=geometry(laser,pic,row['anchor'])
        f=vs[t];w=window(vs,t);led.by.pop(t-5,None)
        ensure(row['t']==t and encode(subset(f))==encode(row['source']),'sources')
        U,k,local,cross=hypotheses(w)
        for key,v in [('U',U),('k',k),('local',local),('cross',cross)]:
            ensure(np.array_equal(v,row[key]),'pool '+key)
        ensure(len(row['tallies'])==len(w),'observations')
        T=[led.access(a,U,g)[1] for a,g in zip(w,row['tallies'])]
        if full or t in (0,39):
            for a,r in zip(w,T):
                raw=obs(a,U)
                validate(raw,r)
                check+=len(U)
            if t in (0,39):qa.compare(f,U[:1],(T[-1][0][:1],T[-1][1][:1],T[-1][2][T[-1][2][:,0]==0]))
        states=decide(w,U,k,T);publish(states,prev)
        for mode,z in states.items():
            ensure(encode(z)==encode(row['states'][mode]),'state '+mode)
            matches+=1
        if not undo and k>1:
            h=next((i for i in states['V2']['rank'][1:] if states['V2']['peaks'][i]==i and T[-1][1][i,1,0]>=3),None)
            if h is not None:
                a=labels(T[-1][2],1,h)
                v=labels(obs(f,U[h:h+1])[2],1,0)
                ensure(np.array_equal(a,v) and encode(refine([f],U[h],[a]))==encode(refine([f],U[h],[v])),'loser')
                undo=1
    ensure(matches==280,'modes')
    return dict(states=matches,independent=check,loser=undo)
@lru_cache(maxsize=3)
def front(url,sha,interval):
    import frontjob
    return frontjob.read(fetch((url,sha,interval)))
def task(args):
    try:
        start=now();cpu=time.process_time()
        laser,pic=[front(*v) for v in args['inputs']]
        a=now()
        vs=geometry(laser,pic,args['anchor'])
        g=now();rows,report=produce(vs,args['anchor']);e=now()
        b=parquet(rows);del rows
        c=now();key=args['out'];fetch(key[0],b);d=now()
        restored=fetch(key[1])
        ensure(b==restored,'readback')
        r=now();recheck=replay(restored,laser,pic,full=args['full'])
        z=now()
        report.update(recheck=recheck,j=args['j'],sha256=digest(b),bytes=len(b),load=a-start,view=g-a,
            compute=e-g,codec=c-e,write=d-c,read=r-d,replay=z-r,wall=z-start,cpu=time.process_time()-cpu,
            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        persist(args['journal'],enc(report))
        return report
    except BaseException as exc:
        lines='.'.join(str(f.lineno) for f in traceback.extract_tb(exc.__traceback__)[-4:])
        raise ValueError(str(args['j'])+' '+type(exc).__name__+' '+lines+' '+str(exc)[:18].replace('/','-')) from None
def system():
    stats={}
    for name in ('cpu.max','memory.max','memory.peak','memory.current','cpu.stat'):
        p=Path('/sys/fs/cgroup')/name
        if p.is_file():stats[name]=p.read_text()[:250]
    return dict(limits=stats,space=shutil.disk_usage('.').free)
def execute(job):
    import frontjob
    start=now();initial=system()
    assert not __debug__ is False
    tests=qa.main();tests['rejection']=negative()
    ensure(frontjob.version()==job['versions'],'environment')
    tasks=job['tasks'];ensure(len(set(x['j'] for x in tasks))==len(tasks),'unique id')
    progress(job,'ready',qa=tests,cpu=initial['limits'].get('cpu.max'))
    result=[]
    with ProcessPoolExecutor(3,mp_context=mp.get_context('fork')) as pool:
        work=[pool.submit(task,t) for t in tasks]
        for fut in as_completed(work):
            try:result.append(fut.result())
            except BaseException as ex:
                for f in work:f.cancel()
                progress(job,'stopping',done=len(result),kind=type(ex).__name__,reason=str(ex)[:54])
                raise
            if len(result)%4==0 or len(result)==1:
                progress(job,'computing',done=len(result),seconds=now()-start,bytes=sum(v['bytes'] for v in result),
                       seconds_per_episode=np.median([r['wall'] for r in result]))
    ensure(len(result)==len(tasks),'completion')
    # Fresh third GET, reversed order, single process. Different from each writer and replay.
    progress(job,'readback',count=len(result),seconds=now()-start)
    tick=now();proof={}
    by={a['j']:a for a in result}
    for t in tasks[::-1]:
        j=t['j']
        key=t['out'][1].copy();key[1]=by[j]['sha256']
        b=fetch(key)
        ensure(len(b)==by[j]['bytes'],'object length')
        proof[str(j)]=digest(b)
        if t['full']:
            laser,pic=[front(*v) for v in t['inputs']]
            replay(b,laser,pic,True)
    return dict(spec=job['spec'],tests=tests,version=frontjob.version(),initial=initial,final=system(),
        proof=proof,reports=result,wall=now()-start,independent_wall=now()-tick)
