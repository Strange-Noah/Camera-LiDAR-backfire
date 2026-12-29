"""Read only the 57 unjournaled pressure blobs. Never mark predictions accepted."""
import time,requests,hashlib
from concurrent.futures import ThreadPoolExecutor,as_completed
from cloudio import progress,digest,enc,ensure
from bench import encode
from solver import audit
def ranged(t):
    size=t['size'];etag=t['etag']
    out=bytearray()
    for start in range(0,size,8<<20):
        end=min(size,start+(8<<20))-1
        for attempt in range(5):
            try:
                r=requests.get(t['url'],headers={'If-Match':etag,'Range':f'bytes={start}-{end}'},
                               timeout=(12,90),allow_redirects=False)
                if r.status_code in (429,500,502,503,504):raise OSError('retry transfer')
                ensure(r.status_code==206 and r.headers['Content-Range']==f'bytes {start}-{end}/{size}'
                       and r.headers['ETag']==etag and len(r.content)==end-start+1,'pressure range')
                out.extend(r.content);break
            except (requests.RequestException,OSError):
                if attempt==4:raise OSError('range transfer') from None
                time.sleep(2**attempt)
    ensure(len(out)==size and hashlib.md5(out,usedforsecurity=False).hexdigest()==etag.strip('"'),'object ETag')
    return out
def check(t):
    from private_worker import records
    b=ranged(t);trace=[]
    def rows():
        for i,z in enumerate(records(b)):
            if i==0:ensure(digest(enc(z['anchor']))==t['anchor'],'pressure anchor')
            trace.append(digest(encode(z['states'])))
            yield z
    n=audit(rows(),40)
    return dict(uid=t['uid'],sha256=digest(b),trace=digest(enc(trace)),states=n,bytes=len(b))
def verify(job):
    ensure(len(job['tasks'])==57 and job['n']==40,'pressure recovery only')
    done=[];errors=[]
    with ThreadPoolExecutor(3) as pool:
        futures={pool.submit(check,t):i for i,t in enumerate(job['tasks'])}
        for f in as_completed(futures):
            try:done.append(f.result())
            except Exception as e:errors.append([futures[f],type(e).__name__])
            progress(job,'restoring',done=len(done),failed=errors,bytes=sum(x['bytes'] for x in done))
    return dict(recovered=done,failed=errors,source=job['source'],replay_required=True)
