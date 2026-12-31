"""Run a frozen, single train-inner task on one CPU. No provider APIs."""
import argparse,gzip,os,sys,json,time,resource,platform
from pathlib import Path
from plan import *
def pin(cpu):
    if hasattr(os,'sched_getaffinity'):
        mask=os.sched_getaffinity(0)
        insist(cpu in mask,'cpu unavailable')
        os.sched_setaffinity(0,{cpu})
def ticks():
    p=Path('/proc/self/task')
    if not p.is_dir():
        return {}
    out={}
    for f in p.glob('*/stat'):
        try:
            s=f.read_text().rsplit(')',1)[1].split()
            out[f.parent.name]=int(s[11])+int(s[12])
        except (FileNotFoundError,ProcessLookupError):
            pass
    return out
def delta(a,b):
    return dict(before=len(a),after=len(b),active_ticks=sum(n>a.get(k,0) for k,n in b.items()),
                cpu_ticks={k:n-a.get(k,0) for k,n in b.items() if n>a.get(k,0)})
def safe(x):
    if hasattr(x,'tolist'):
        return x.tolist()
    raise TypeError(type(x).__name__)
def save(dest,obj):
    import tempfile
    b=gzip.compress(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False,default=safe).encode(),mtime=0)
    dest.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    temp=dest.with_suffix('.partial.'+str(os.getpid()))
    with temp.open('xb') as f:
        f.write(b);f.flush();os.fsync(f.fileno())
    os.link(temp,dest)
    temp.unlink()
    return sha(b)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('id',choices=[x['id'] for x in tasks()])
    p.add_argument('--cpu',type=int,required=True)
    p.add_argument('--stop-at',type=int,required=True)
    for k in ('grants','cache','out','cal'):
        p.add_argument('--'+k,type=Path,required=k!='cal')
    p.add_argument('--index',required=True)
    p.add_argument('--cal-sha')
    args=p.parse_args()
    insist(sys.flags.optimize==0,'enable checks')
    pin(args.cpu)
    insist(0<args.stop_at-time.time()<=15120,'worker limit')
    from geometry import R
    from data import fetch,restore,motion,validate_cal
    from static_eval import run_static
    from closed import initial,closed
    from threadpoolctl import threadpool_limits
    from importlib.metadata import version
    os.umask(0o077)
    task=next(t for t in tasks() if t['id']==args.id)
    i=task['track']; clock=task['kind']=='clock'
    dest=args.out/(args.id+'.json.gz')
    insist(not dest.exists(),'already completed')
    def tick():
        if time.time()>=args.stop_at:
            raise TimeoutError('worker cutoff')
    cal=None
    if args.cal:
        c=args.cal.read_bytes()
        insist(sha(c)==args.cal_sha,'calibration hash')
        cal=validate_cal(json.loads(c))
    else:
        insist(args.cal_sha is None,'unbound scales')
    start=time.perf_counter()
    with threadpool_limits(1):
        meta,blobs,sid=fetch(args.grants,args.index,i,args.cache,clock,tick)
        frames,raw,G,times=restore(meta,blobs,motion(args.grants) if clock else None)
        event=events(i).index(task['event'])
        t=initial(G,task['event'])
        res=dict(task=task,engine=ENGINE,registration=REG,scene=meta['scene'],input_sha=sid,
            schedule=sha(enc(make())),cal_sha=args.cal_sha,solver=os.environ.get('SCREEN_SOLVER','one'),
            package_versions={a:version(a) for a in ['scipy','numpy','clarabel','Py-BOBYQA','opencv-python-headless']},
            python=platform.python_version(),cpu=args.cpu,setup_s=time.perf_counter()-start,
            timestamps=times,reference=G.as_rotvec())
        before=ticks()
        if not clock:
            res['static']=run_static(frames,t,G,i,event,cal,tick)
        res['loops']=closed(raw if clock else frames,t,G,times,i,event,tick,clock)
        res['threads']=delta(before,ticks())
        res.update(wall_s=time.perf_counter()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    tick()
    print(task['id'],save(dest,res),flush=True)

if __name__=='__main__':
    main()
