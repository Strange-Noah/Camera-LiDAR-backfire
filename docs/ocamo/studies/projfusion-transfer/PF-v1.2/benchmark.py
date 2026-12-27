"""Bounded synthetic engineering check, no nuScenes inference or fitting."""
import time,random,threading,subprocess,json,sys,statistics
import torch,numpy as np
from pathlib import Path
from pf_backend import load_frozen
from batch import Batched
def case(i):
    g=np.random.default_rng(i+140)
    rgb=g.normal(size=(3,224,448)).astype('f')
    xyz=g.uniform([-9,-4,3],[9,4,44],size=(8192,3)).astype('f')
    k=np.array([[300+i%5*10,0,222+i%5],[0,312-i%5*13,110+i%5],[0,0,1.]])
    init=np.eye(4)
    init[:3,3]=[.5+.005*i,.02,-.2]
    return (rgb,xyz,k,init,i%2==0,10+i)

def errors(a,b):
    return float(max(np.abs(x[2]-y[2]).max() for x,y in zip(a,b)))
def measure():
    net=Batched(load_frozen())
    items=[case(i) for i in range(96)]
    singles=[net.run(*x) for x in items[:6]]
    out=dict(device=torch.cuda.get_device_name(),keys=len(net.net.state_dict()),synthetic=True,rows=[])
    for b in (1,6,12,24,48,96):
        try:
            args=items[:b]
            actual=net.run_many(args)
            referr=max(errors(x,y) for x,y in zip(actual,singles))
            permerr=max(errors(x,y) for x,y in zip(net.run_many(args[::-1])[::-1],actual))
            center=max(np.linalg.norm(np.linalg.inv(x[3])[:3,3]-np.linalg.inv(y[-1][-1])[:3,3])
                       for x,y in zip(args,actual) if x[4])
            torch.cuda.synchronize()
            samples=[]
            done=threading.Event()
            def sample():
                while not done.is_set():
                    try:
                        s=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True)
                        samples.append(int(s.strip().splitlines()[0]))
                    except Exception:break
                    done.wait(.25)
            t=threading.Thread(target=sample,daemon=True)
            torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            t.start()
            n=0
            try:
                while n<4 or time.monotonic()-start<3:
                    net.run_many(args)
                    n+=1
                torch.cuda.synchronize()
                elapsed=time.monotonic()-start
            finally:
                done.set()
                t.join(timeout=1)
            valid=bool(referr<=1e-5 and permerr<=1e-5 and center<=1e-6)
            out['rows'].append(dict(batch=b,steps=3,repeats=n,seconds=elapsed,camera_frames_s=b*n/elapsed,
                scalar_max_abs=referr,permutation_max_abs=permerr,center_drift_m=float(center),
                peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                gpu_util_pct=samples[1:],eligible=valid))
        except torch.cuda.OutOfMemoryError:
            out['rows'].append(dict(batch=b,oom=True))
            break
        finally:
            Path('benchmark.json').write_text(json.dumps(out))
        if torch.cuda.max_memory_allocated()>.60*torch.cuda.get_device_properties(0).total_memory:break
    print(json.dumps(out))
if __name__=='__main__':measure()
