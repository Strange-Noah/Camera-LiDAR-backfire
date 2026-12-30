"""One blind consumer for the original d28a partial. No front, labels or solver."""
from hashlib import sha256
from mmap import mmap, ACCESS_READ
from tempfile import TemporaryFile
import time,resource
from cloudio import digest,ensure,enc,fetch,progress

def audit_file(ref,n,records,audit):
    parts,sha,mode=ref
    ensure(mode=='pieces' and parts and len(sha)==64,'parts required')
    h=sha256()
    with TemporaryFile() as f:
        for part in parts:
            ensure(len(part[1])==64 and not part[2],'part identity')
            data=fetch(part)
            ensure(digest(data)==part[1],'part mismatch')
            h.update(data)
            ensure(f.write(data)==len(data),'short write')
            del data
        length=f.tell()
        ensure(length>0 and h.hexdigest()==sha,'input digest')
        f.flush()
        with mmap(f.fileno(),0,access=ACCESS_READ) as blob:
            ensure(len(blob)==length and digest(blob)==sha,'disk digest')
            ensure(audit(records(blob),n)==8*n,'reverse states')
    return dict(sha256=sha,bytes=length,states=8*n,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def once(ref,n):
    # The parent never retains expanded frames across trajectories.
    from private_worker import records,audit
    return audit_file(ref,n,records,audit)

def run(job):
    from private_worker import version
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    checks=job['reverse']
    ensure(job['mode']=='replay' and job['n']==40 and job['tasks']==[] and job['processes']==1
           and not set(job).intersection(['front','anchors','truth','prediction_lock']),'blind')
    ensure(len(checks)==len(set(t['uid'] for t in checks))==56 and
           digest(enc([[t['uid'],t['blob'][1]] for t in checks]))==job['binding'],'coverage')
    start=time.monotonic()
    rev={};details=[]
    for t in reversed(checks):
        with ProcessPoolExecutor(1,mp_context=mp.get_context('fork')) as pool:
            row=pool.submit(once,t['blob'],job['n']).result()
        ensure(row['sha256']==t['blob'][1] and row['bytes']==t['bytes'],'source length')
        rev[t['uid']]=row['sha256']
        details.append(dict(uid=t['uid'],**row))
        progress(job,'reverse-read',done=len(rev),total=len(checks),solved=0,peak=row['peak'])
    return dict(version=version(),reports=[],proof={},reverse=rev,details=details,processes=1,
                binding=job['binding'],wall=time.monotonic()-start)
