"""Private Kaggle streaming front end. Never write unrelated archive members to disk."""
import hashlib,tarfile,os,tempfile,json
from time import monotonic
from pathlib import Path
from cloudio import ensure,digest,fetch,enc,progress,persist,ThreadPoolExecutor
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from private_worker import pack,unpack,extract,encode,version

def chunks(job):
    with ThreadPoolExecutor(5) as pool:
        parts=job['parts']
        pending={i:pool.submit(fetch,w) for i,w in enumerate(parts[:5])}
        for i in range(len(parts)):
            b=pending.pop(i).result()
            if i+5<len(parts):pending[i+5]=pool.submit(fetch,parts[i+5])
            if i%12==0:progress(job,'stream',part=i,total=len(parts))
            yield b
class Reader:
    def __init__(self,job):
        self.source=chunks(job);self.hash=hashlib.sha256();self.buf=memoryview(b'')
    def read(self,n):
        if not self.buf:
            self.buf=memoryview(next(self.source,b''))
            self.hash.update(self.buf)
        out=self.buf[:n];self.buf=self.buf[n:]
        return out.tobytes()
    def finish(self):
        while self.read(2**22):pass
        return self.hash.hexdigest()

def prepare(job):
    route=json.loads(fetch(job['route']))
    keep=job['keep'];ensure(len(keep)==len(set(keep))>0 and set(keep)<=route.keys(),'route')
    wanted={}
    for s in keep:
        camera=route[s];ensure(len(camera)==7,'channels')
        for k,names in enumerate(camera):
            ensure(39<=len(names)==len(camera[0])<=41,'length')
            for t,name in enumerate(names):
                ensure(name.startswith('samples/') and name not in wanted,'sensor')
                wanted[name]=(s,k,t)
    stream=Reader(job);wall=monotonic()
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        def path(s,k,t):return root/(digest(enc([s,k,t]))+'.frame')
        seen=set()
        with tarfile.open(mode='r|gz',fileobj=stream,bufsize=1<<20) as tar:
            for m in tar:
                name=m.name.removeprefix('./')
                if name not in wanted:continue
                ensure(m.isfile() and 0<m.size<2**22 and name not in seen,'archive member')
                b=tar.extractfile(m).read()
                ensure(len(b)==m.size,'member length')
                path(*wanted[name]).write_bytes(b);seen.add(name)
        ensure(stream.finish()==job['archive'] and seen==set(wanted),'archive verification')
        elapsed=monotonic()-wall;done={}
        with ProcessPoolExecutor(3,mp_context=mp.get_context('fork')) as pool:
            for s in keep:
                done[s]=[]
                for k,names in enumerate(route[s]):
                    items=[(k,path(s,k,t).read_bytes()) for t in range(len(names))]
                    rows=list(pool.map(extract,items))
                    b=pack(rows);ensure(encode(unpack(b))==encode(rows),'front codec')
                    p=persist(job['dest'][s][k],b)
                    done[s].append(dict(blob=p,frames=len(rows)))
                    progress(job,'archive-front',scene=len(done),channel=k,seconds=monotonic()-wall)
                    del b,rows,items
                persist(job['journal'][s],enc(done[s]))
        return dict(scenes=done,version=version(),stream=elapsed,wall=monotonic()-wall)
