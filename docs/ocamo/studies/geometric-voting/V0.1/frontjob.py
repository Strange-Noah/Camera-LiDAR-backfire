"""Private CPU workers for two complete, allowlisted fit observations."""
import time,platform,hashlib,os
import numpy as np
import cv2
import scipy
import pyarrow as pa
from io import BytesIO
from cloudio import fetch,persist,progress,ensure,digest,ThreadPoolExecutor,enc
from features import lidar,image
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

def pack(rows):
    arrays={}
    for i,row in enumerate(rows):
        for k,v in row.items():
            key=f'{i}/{k}'
            if k=='refs':
                arrays[key+'ptr']=np.r_[0,np.cumsum(list(map(len,v)))].astype('<i4')
                v=np.concatenate(v).astype('<i4') if len(v) else np.array([],dtype='<i4')
            arrays[key]=np.asarray(v)
            ensure(not arrays[key].dtype.hasobject,'object dtype')
    stream=BytesIO()
    np.savez(stream,**arrays)
    buf=stream.getvalue()
    return len(buf).to_bytes(8,'little')+pa.compress(buf,codec='zstd',asbytes=True)
def read(b):
    raw=pa.decompress(b[8:],decompressed_size=int.from_bytes(b[:8],'little'),codec='zstd',asbytes=True)
    rows=[]
    with np.load(BytesIO(raw),allow_pickle=False) as arrays:
        for key in arrays.files:
            n,k=key.split('/')
            if len(rows)==int(n):rows.append({})
            rows[int(n)][k]=arrays[key]
    for row in rows:
        if 'refsptr' in row:
            ptr=row.pop('refsptr')
            row['refs']=np.split(row['refs'],ptr[1:-1]) if len(ptr)>1 else []
    return rows
def version():
    return dict(python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__,scipy=scipy.__version__,pyarrow=pa.__version__,machine=platform.machine(),cpu=os.cpu_count())
def extract(task):
    tag,b=task;start=time.monotonic()
    if tag==6:
        row=lidar(b)
        stats=[len(row['ends']),len(row['E']),*np.bincount(row['types'],minlength=3).tolist()]
    else:
        row=image(b)
        stats=[len(row['lines']),len(set(row['groups'])),len(row['xy']),*np.bincount(row['types'],minlength=2).tolist()]
    return row,stats,time.monotonic()-start
def generate(job):
    t0=time.monotonic();aggregate=[]
    with ProcessPoolExecutor(3,mp_context=mp.get_context('fork')) as pool, ThreadPoolExecutor(10) as net:
        for scene,channels in enumerate(job['sources']):
            stats=[]
            for tag,group in enumerate(channels):
                tick=time.monotonic()
                frames=list(net.map(fetch,group))
                ensure(len(frames)==40,'frame count')
                duration=time.monotonic()-tick
                v=list(pool.map(extract,[(tag,b) for b in frames]))
                block=pack([r[0] for r in v])
                # Recovery check: compare all serialized fields in original order.
                ensure(pack(read(block))==block,'repack')
                val=persist(job['dest'][scene][tag],block)
                stats.append(dict(blob=val,download=duration,wall=time.monotonic()-tick,counts=[r[1] for r in v],cpu_wall=[r[2] for r in v]))
                progress(job,'front',scene=scene,tag=tag,seconds=round(time.monotonic()-t0,2),
                    medians=np.median([r[1] for r in v],0).tolist(),bytes=len(block))
                del v,block,frames
            aggregate.append(stats)
    return dict(version=version(),shards=aggregate,wall=time.monotonic()-t0,spec=job['spec'])

