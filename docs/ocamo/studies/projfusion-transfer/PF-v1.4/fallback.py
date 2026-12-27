"""Bounded 24/1 qualification. Completely disjoint from Test scoring.
Compare every update in two complete six-view four-arm cases to the scalar reference.
"""
import sys,json,tarfile,subprocess,threading,time,traceback
from pathlib import Path
from contextlib import ExitStack
import numpy as np,torch
from fast import Shared
from single import Single
from pf_backend import Backend,load_frozen
from transport import unpack,enc
from online13 import Tracker,advance
from pipeline import frames,prepare,validate_group
root=Path(sys.argv[1])
lengths=json.loads(sys.argv[2])
assert lengths==[40,40]
report={}
def mark(**kw):
    report.update(kw)
    f=root/'snapshot.tmp';f.write_bytes(enc(report));f.replace(root/'snapshot.json')
def steps(backend,kind,subset=True,reference=None):
    start=time.monotonic()
    count=changed=status_bad=0
    first=None;maxerr=peak=0.;ticks=[];saved=[];util=[]
    with ExitStack() as stack:
        inputs=[];tracks=[];jobs=[]
        for j,n in enumerate(lengths):
            ar=stack.enter_context(tarfile.open(root/('input%d'%j),'r:'))
            job,it=unpack(ar,n)
            # Includes all ten positions sampled in the independent handoff.
            if subset:job=job[24*j:24*(j+1)]
            inputs.append((it,job));jobs.extend(job)
            tracks.extend(Tracker(backend,r['camera'],r['start'],r['arm'],r['crop']) for r in job)
        for i in range(40 if subset else 5):
            t=time.monotonic()
            fields=[]
            for it,job in inputs:
                obs=frames(it)
                fields.extend(prepare(r,obs) for r in job)
            out=advance(tracks,fields)
            validate_group(jobs,out,i)
            data=[]
            for z,r in enumerate(out):
                assert r['status'] in ('OK','NO_POINTS')
                if r['status']=='NO_POINTS':assert r['visible']==0 and np.array_equal(r['after'],r['before'])
                matrices=np.stack([r['after']]+[v[2] for v in r['steps']])
                data.append((r['sample_hash'],r['status'],matrices))
                if r['arm']=='3D':
                    origin=np.linalg.inv(jobs[z]['start'])[:3,3]
                    peak=max(peak,float(np.max(np.linalg.norm(np.linalg.inv(matrices)[:,:3,3]-origin,axis=1))))
                if reference is not None:
                    a,b,c=reference[i][z]
                    changed+=int(a!=r['sample_hash'])
                    status_bad+=int(b!=r['status'])
                    if b==r['status']:maxerr=max(maxerr,float(np.max(abs(c-matrices))))
                    if first is None and (a!=r['sample_hash'] or b!=r['status'] or maxerr>1e-5):
                        first=dict(frame=i+1,row=z,channel=r['camera'],arm=r['arm'],crop=r['crop'])
            count+=len(out);saved.append(data);ticks.append(time.monotonic()-t)
            if i%5==4 or not subset:mark(stage=kind,step=i+1,count=count,mismatch=changed,delta=maxerr)
    elapsed=time.monotonic()-start
    info=dict(kind=kind,n=count,sample_forks=changed,status_mismatch=status_bad,maxdelta=maxerr,
        first_failure=first,peak_center=peak,elapsed=elapsed,tick=ticks,rows_s=count/elapsed,
        steady_rows_s=(count-len(out))/sum(ticks[1:]),passed=bool(not changed and not status_bad and maxerr<=1e-5 and peak<=1e-6))
    if hasattr(backend,'modes'):info['graphs']=backend.modes()
    return saved,info
def main():
    torch.manual_seed(12);net=load_frozen()
    # Recompute scalar anchors after the fresh-process boundary. No prior GPU state is valid.
    ref,stats=steps(Backend(net),'original_single')
    tests=[stats]
    mark(comparisons=tests)
    candidate=None
    for name,init in [('single_eager',lambda:Single(net))]:
        try:
            obj=init()
            _,check=steps(obj,name,reference=ref)
            tests.append(check)
            mark(comparisons=tests)
            if check['passed']:
                candidate=obj;break
        except Exception as err:
            tests.append(dict(kind=name,passed=False,error=type(err).__name__,where=[[Path(x.filename).name,x.lineno] for x in traceback.extract_tb(err.__traceback__)[-5:]]))
            mark(comparisons=tests)
            net.encoder.clear_buffer()
    if candidate is None:
        candidate=Backend(net)
        name='original_single'
    torch.cuda.reset_peak_memory_stats()
    util=[];stop=threading.Event()
    def watch():
        while not stop.is_set():
            try:
                u=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True,timeout=4)
                util.append([int(x) for x in u.splitlines()[0].split(',')])
            except Exception:pass
            stop.wait(.5)
    th=threading.Thread(target=watch,daemon=True);th.start()
    if hasattr(candidate,'counts'):candidate.counts.clear()
    try:
        _,speed=steps(candidate,'all_528_x5',subset=False)
    finally:stop.set();th.join(5)
    speed.update(counts=dict(getattr(candidate,'counts',{})),memory_MiB=torch.cuda.max_memory_allocated()/2**20,
        gpu_mean=float(np.mean([x[0] for x in util])) if util else None,
        gpu_median=float(np.median([x[0] for x in util])) if util else None,
        samples=len(util))
    mark(stage='qualified',choice=name,speed=speed,comparisons=tests)
if __name__=='__main__':main()
