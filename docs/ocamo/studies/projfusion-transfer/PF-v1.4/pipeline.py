"""Overlap decode and durable recording. Never pass true calibration or scores to this process."""
import time,tarfile,hashlib,gzip,os,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import numpy as np
from transport import enc,unpack
from online13 import Prepared,Tracker,CHANNELS,shared,advance

def validate_group(jobs,results,i):
    groups={}
    for j,r in zip(jobs,results):
        assert j['camera']==r['camera'] and r['arm']==j['arm'] and j['crop']==r['crop']
        groups.setdefault(j['seed_key'],{})[j['arm'],j['crop']]=r
    err=0.
    for g in groups.values():
        if len(g)!=4:continue
        assert g['3D','initial']['sample_hash']==g['6D','initial']['sample_hash']
        if i==0:
            assert len(set(r['sample_hash'] for r in g.values()))==1
            for a in ('6D','3D'):
                err=max(err,float(np.max(abs(g[a,'current']['after']-g[a,'initial']['after']))))
            assert err<=1e-5
    return err

def frames(it):
    f,seeds=next(it)
    assert set(f)==set(CHANNELS) and len({v.sample for v in f.values()})==1
    return {k:shared(v) for k,v in f.items()},seeds

def prepare(row,frame):
    obs,seeds=frame
    a,b=seeds[row['seed_key']]
    return Prepared(**vars(obs[row['camera']]),crop_seed=a,model_seed=b)

class Writer:
    def __init__(self,path,jobs):
        self.path=path;self.f=gzip.open(path,'wb',compresslevel=1)
        self.hashes={r['id']:hashlib.sha256() for r in jobs}
        self.count=0
    def write(self,i,jobs,outputs,ms):
        assert len(jobs)==len(outputs)==len(self.hashes) and self.count==i
        self.f.write(enc(dict(i=i,timing=ms))+b'\n')
        for j,r in zip(jobs,outputs):
            if r['status']=='INVALID_UPDATE':
                bits=[[np.asarray(a,dtype='<f8').tobytes().hex() for a in t] for t in r['steps']]
                r=dict(r,steps=[],invalid_step_bits=bits)
            b=enc([j['id'],r])+b'\n'
            self.f.write(b);self.hashes[j['id']].update(b)
        self.count+=1
    def finish(self,n):
        self.f.close()
        assert self.count==n
        return dict(frames=n,bytes=self.path.stat().st_size,output_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),
                    trajectories={k:h.hexdigest() for k,h in self.hashes.items()})

def replay_many(backend,packets,root,progress):
    tic=time.monotonic()
    total=valid=invalid=empty=0;peak_drift=0.;times=[]
    with ExitStack() as stack,ThreadPoolExecutor(3) as pre,ThreadPoolExecutor(2) as post:
        live=[];ids=set()
        for j,(file,n) in enumerate(packets):
            tar=stack.enter_context(tarfile.open(file,'r:'))
            members=[m.name for m in tar.getmembers()]
            assert len(set(members))==len(members)==1+8*n
            job,it=unpack(tar,n)
            assert len(job)==264
            ids.update(x['id'] for x in job)
            tracks=[Tracker(backend,x['camera'],x['start'],x['arm'],x['crop']) for x in job]
            live.append(dict(it=it,n=n,jobs=job,tracks=tracks,next=pre.submit(frames,it),
                    writer=Writer(root/('rows%d.gz'%j),job),pending=None))
        assert len(ids)==sum(len(l['jobs']) for l in live)
        for i in range(max(l['n'] for l in live)):
            t0=time.monotonic()
            running=[l for l in live if i<l['n']]
            tf=[];tracks=[]
            for l in running:
                data=l['next'].result()
                if i+1<l['n']:l['next']=pre.submit(frames,l['it'])
                tf.extend(prepare(r,data) for r in l['jobs']);tracks.extend(l['tracks'])
            t1=time.monotonic()
            results=advance(tracks,tf)
            t2=time.monotonic()
            total+=len(results);valid+=sum(r['status']=='OK' for r in results)
            invalid+=sum(r['status']=='INVALID_UPDATE' for r in results)
            for result in results:
                if result['status']=='NO_POINTS':
                    if not (result['visible']==0 and not result['steps'] and
                            result['sample_hash']==hashlib.sha256(b'').hexdigest() and
                            np.array_equal(result['before'],result['after'])):
                        raise ArithmeticError('invalid empty observation')
                    empty+=1
            assert valid+invalid+empty==total
            ms=dict(input_s=t1-t0,advance_s=t2-t1)
            for j,l in enumerate(running):
                part=results[j*264:(j+1)*264]
                validate_group(l['jobs'],part,i)
                for track,r in zip(l['tracks'],part):
                    if track.arm=='3D' and r['status']=='OK':
                        center=np.linalg.inv(track.initial)[:3,3]
                        for _,_,x in r['steps']:
                            peak_drift=max(peak_drift,float(np.linalg.norm(np.linalg.inv(x)[:3,3]-center)))
                if l['pending']:l['pending'].result()
                l['pending']=post.submit(l['writer'].write,i,l['jobs'],part,ms)
            times.append(time.monotonic()-t0)
            if i%4==0:progress(dict(step=i+1,rows=total,valid=valid,elapsed=time.monotonic()-tic))
        for l in live:l['pending'].result()
        receipts=[l['writer'].finish(l['n']) for l in live]
    elapsed=time.monotonic()-tic
    return dict(rows=total,valid=valid,invalid=invalid,no_points=empty,center_drift_m=peak_drift,elapsed=elapsed,
                rate=total/elapsed,tick_seconds=times),receipts

