"""Preflight only. No true poses/labels/conditions/score tables. Input-only subprocess."""
import json,time,sys,subprocess,threading,tarfile
from pathlib import Path
import numpy as np,torch
from fast import Shared
from pf_backend import load_frozen,Backend
from batch import Batched
from pipeline import replay_many,frames,prepare,validate_group
from online13 import advance,Tracker,select
from transport import unpack,enc
from collections import Counter

root=Path(sys.argv[1]); packets=[(root/('input%d'%j),n) for j,n in enumerate(json.loads(sys.argv[2]))]
def mark(**data):
    report.update(data)
    f=root/'snapshot.tmp';f.write_bytes(enc(report));f.rename(root/'snapshot.json')
def diff(a,b):
    assert len(a)==len(b)
    return max(float(np.max(np.abs(x[2]-y[2]))) for ax,bx in zip(a,b) for x,y in zip(ax,bx))
def compare(net,b):
    model=Shared(net,b);baseline=Batched(net);scalar=Backend(net)
    file,n=packets[0]
    with tarfile.open(file,'r:') as tar:
        job,it=unpack(tar,n)
        data=frames(it)
        probes=[]
        for r in job[:96]:
            f=prepare(r,data)
            ids,k=select(f.points,r['start'],f.K,f.crop_seed)
            assert k>0
            probes.append((f.image,f.points[ids].astype('f'),f.K,r['start'],r['arm']=='3D',f.model_seed))
        start=time.monotonic()
        ref=baseline.run_many(probes)
        torch.cuda.synchronize()
        slow=time.monotonic()-start
        pred=model.run_many(probes)
        rev=model.run_many(probes[::-1])[::-1]
        single=[scalar.run(*probes[j]) for j in range(0,96,13)]
        d=dict(batch=b,scalar=diff(single,pred[::13]),reordered=diff(pred,rev),uncached=diff(ref,pred))
        for mode,runner in [('uncached_s',baseline),('cached_s',model)]:
            t0=time.monotonic()
            for _ in range(2):runner.run_many(probes)
            torch.cuda.synchronize()
            d[mode]=(time.monotonic()-t0)/2
        mark(step_check=d,stage='closed_loop')
        # Four linked arms on front, scalar vs cache through a whole drive.
        j0=job[:4]
        def tracks(runner):return [Tracker(runner,r['camera'],r['start'],r['arm'],r['crop']) for r in j0]
        ta,tb=tracks(scalar),tracks(model)
        mismatched=0;loop=0.;same_input=0.;checked=0
        for i in range(n):
            if i:data=frames(it)
            inputs=[prepare(r,data) for r in j0]
            ax=advance(ta,inputs)
            bx=advance(tb,inputs)
            validate_group(j0,bx,i)
            for x,y in zip(ax,bx):
                mismatched+=int(x['sample_hash']!=y['sample_hash'] or x['status']!=y['status'])
                if x['status']==y['status']=='OK':
                    loop=max(loop,diff([x['steps']],[y['steps']]))
                    checked+=1
            if i%10==9:mark(loop_frames=i+1)
        d.update(closed_loop=loop,sample_mismatch=mismatched,pairs=checked,expected=4*n)
        d['pass']=bool(checked==4*n and max(d[k] for k in ('scalar','reordered','uncached','closed_loop'))<=1e-5 and not mismatched)
        return d

def run():
    torch.manual_seed(12)
    net=load_frozen()
    assert torch.cuda.get_device_capability()==(8,9) and type(net.encoder).__name__=='AttenDualFusionNet'
    x=torch.randn(1,32,3,device='cuda')
    import knn_cuda
    _,idx=knn_cuda.KNN(k=3,transpose_mode=True)(x,x)
    assert (idx[:,:,0]==torch.arange(32,device='cuda')).all()
    mark(stage='comparison',device=torch.cuda.get_device_name(),keys=len(net.state_dict()),torch=torch.__version__)
    checks=[]
    for b in [96,24,1]:
        try:d=compare(net,b)
        except torch.cuda.OutOfMemoryError:
            d=dict(batch=b,oom=True,**{'pass':False})
        checks.append(d);mark(checks=checks)
        if d['pass']:break
        torch.cuda.empty_cache()
    # Even a negative numerical check should retain the full engineering speed evidence.
    size=checks[-1]['batch'] if checks[-1]['pass'] else next(c['batch'] for c in checks if not c.get('oom'))
    model=Shared(net,size)
    util=[];stop=threading.Event()
    def sample():
        while not stop.is_set():
            try:
                v=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],text=True,timeout=5)
                util.append([float(x) for x in v.splitlines()[0].split(',')])
            except Exception:pass
            stop.wait(.75)
    thread=threading.Thread(target=sample,daemon=True)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    mark(stage='pressure',batch=size);thread.start()
    try:
        stats,receipts=replay_many(model,packets,root,lambda p:mark(progress=p))
    finally:stop.set();thread.join(6)
    for j,r in enumerate(receipts):(root/('receipt%d'%j)).write_bytes(enc(r))
    stats.update(memory_peak_MiB=torch.cuda.max_memory_allocated()/2**20,device_MiB=torch.cuda.get_device_properties(0).total_memory/2**20,
                 counts=dict(model.counts),gpu_samples=len(util),util_avg=float(np.mean([x[0] for x in util])) if util else None,
                 util_median=float(np.median([x[0] for x in util])) if util else None)
    (root/'telemetry').write_bytes(enc(util))
    eligible=bool(stats['invalid']==0 and 0<stats['valid'] and stats['rows']==stats['valid']+stats['no_points']==sum(n for _,n in packets)*264 and stats['center_drift_m']<=1e-6 and checks[-1]['pass'])
    mark(stage='bench_complete',stats=stats,all_updated=stats['rows']==stats['valid'],numerical_pass=eligible)

report={}
if __name__=='__main__':run()
