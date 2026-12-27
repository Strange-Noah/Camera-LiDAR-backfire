"""Private pressure-test transport. No API keys or public sensor URLs."""
import os, json, time, hashlib, requests, traceback, sys, platform
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
def digest(b):
    return hashlib.sha256(b).hexdigest()
def enc(o):
    return json.dumps(o,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def ensure(cond, reason):
    if not cond: raise ValueError(reason)
def fetch(item, data=None):
    url, sha, interval = item
    for attempt in range(3):
        try:
            headers = {'Range':interval} if interval else {}
            if data is not None:
                ensure(not interval,'range write')
            r=requests.request('PUT' if data is not None else 'GET',url,data=data,
                               headers=headers,allow_redirects=False,timeout=(12,150))
            ensure(r.status_code in ((206,) if interval else (200,201,204)), 'http'+str(r.status_code))
            if interval:
                ensure(r.headers['content-range'].split('/')[0]=='bytes '+interval[6:], 'range')
            b=r.content
            ensure(not sha or digest(b)==sha,'hash')
            return b
        except Exception as e:
            if attempt==2:
                msg=str(e) if isinstance(e,ValueError) and str(e).startswith('http') and len(str(e))<9 else type(e).__name__
                raise IOError('transfer '+msg) from None
            time.sleep(3*(attempt+1))
def persist(item,b):
    put,get=item
    fetch(put,b)
    ensure(fetch(get)==b,'readback')
    return dict(sha256=digest(b),bytes=len(b))
def progress(job,phase,**kw):
    fetch(job['heartbeat'],enc(dict(phase=phase,clock=time.time(),**kw)))
def fault(job,e):
    frames=[[Path(x.filename).name,x.lineno] for x in traceback.extract_tb(e.__traceback__)[-7:]]
    msg=str(e) if type(e) in [ValueError,OSError] and len(str(e))<60 and '/' not in str(e) else ''
    progress(job,'failed',kind=type(e).__name__,at=frames,detail=msg)
def run(job):
    try:
        ensure(not any(os.path.exists('/dev/nvidia'+str(i)) for i in range(2)),'CPU only')
        progress(job,'start',python=platform.python_version(),n=os.cpu_count())
        if job['mode']=='prepare':
            import prepare_v
            results=prepare_v.prepare(job)
        elif job['mode']=='front':
            import frontjob
            results=frontjob.generate(job)
        elif job['mode']=='extraction_flow':
            import extraction_flow
            results=extraction_flow.execute(job)
        elif job['mode']=='sensor_join':
            import sensor_join
            results=sensor_join.execute(job)
        elif job['mode']=='trace':
            import loss_trace
            results=loss_trace.execute(job)
        elif job['mode']=='audit':
            import audit
            results=audit.execute(job)
        else:
            import bench
            results=bench.execute(job)
        check=persist(job['receipt'],enc(results))
        progress(job,'ok',**check)
    except BaseException as e:
        fault(job,e)
        raise RuntimeError('private CPU task failed; see sanitized R2 receipt') from None

