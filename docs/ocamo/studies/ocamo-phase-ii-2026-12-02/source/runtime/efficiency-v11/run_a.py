"""Matched real-track training audit, using the same model seed and optimizer."""
from pathlib import Path
from time import perf_counter,process_time
import importlib.util,json,resource,sys, tempfile

import numpy as np
import torch

from phase_ii.archive import Archive
from phase_ii.common import atomic_json,file_digest,population
from phase_ii.line_a.cloud import frozen_module,load_track,read_protocol
from phase_ii.line_a.evaluation import evaluate
from phase_ii.line_a.responses import tensor_objective,windows
from phase_ii.line_a.training import features,_selection
from exact_cache import ExactTrackCache

out=Path(sys.argv[1]); cache_path=Path(sys.argv[2])
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
def timed(function):
    w,c=perf_counter(),process_time()
    value=function()
    return value,dict(wall=perf_counter()-w,cpu=process_time()-c)
base=Path("/tmp/ocamo-phase-ii-rc1/base")
model,data=(frozen_module(base,k) for k in ('model','data'))
archive=Archive()
spec=population("train",pilot=True)[0]
raw,load_time=timed(lambda:load_track(archive,spec,None,data,"X0"))
cache=ExactTrackCache(cache_path,"X0",dict(benchmark="exact-v1",code=file_digest(Path(__file__).with_name("exact_cache.py"))))
_,cache_write=timed(lambda:cache.get(spec,lambda:raw))
restored,cache_read=timed(lambda:cache.get(spec,lambda:None))
for k in ("odd","even","counts","radii","scale_a","scale_c","gt_feature_loss"):
    np.testing.assert_array_equal(getattr(raw.response,k),getattr(restored.response,k))
for k in ("x0","teacher"):
    np.testing.assert_array_equal(getattr(raw,k),getattr(restored,k))
for a,b in zip(raw.feature_ids,restored.feature_ids,strict=True):
    np.testing.assert_array_equal(a,b)
meta=read_protocol("v1_descriptor_preprocessing.json")
scales={"X0":(meta["mean"],meta["std"])}
old_x,x_time=timed(lambda:features(raw,"X0",scales))
new_x=features(restored,"X0",scales)
assert torch.equal(old_x,new_x)
theta_scales=tuple(torch.tensor(getattr(raw.response,k).reshape(3,13)[:,0]) for k in ("scale_a","scale_c"))
mass=torch.as_tensor(raw.response.counts)
teacher=torch.as_tensor(raw.teacher)
ac=torch.as_tensor(np.column_stack((raw.response.odd,raw.response.even)))
version=importlib.util.spec_from_file_location("phase_ii.line_a.efficiency_eval",out/"evaluation.py")
fast=importlib.util.module_from_spec(version); version.loader.exec_module(fast)
def update(route,x,y,response,paired):
    torch.manual_seed(20261127)
    m=model.Predictor("M2",x.shape[1])
    optimizer=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
    w,forward=timed(lambda:m(x,mass))
    if route=="v1":
        def loss():
            _,a,b=model.terms(w,y,paired,mass,theta_scales)
            return (a+b).mul(.5) @ w.new_tensor([4.,1.,1.],dtype=torch.float64)
    else:
        def loss():
            return tensor_objective("G0",w,y,response,windows("Tmix"),frozen_g0=model)[0]
    value,eval_time=timed(loss)
    _,backward=timed(value.backward)
    gradient=torch.cat([p.grad.flatten() for p in m.parameters()])
    _,opt_time=timed(optimizer.step)
    return (w.detach().numpy(),float(value.detach()),gradient,optimizer.state_dict(),m.state_dict(),
            dict(forward_and_projection=forward,loss_and_aggregation=eval_time,backward=backward,optimizer=opt_time))

v1=update("v1",old_x,teacher,raw.response,ac)
v2=update("phase_ii",old_x,teacher,raw.response,ac)
v3=update("phase_ii",new_x,torch.as_tensor(restored.teacher),restored.response,ac)
np.testing.assert_allclose(v1[1],v2[1],atol=1e-10,rtol=0)
torch.testing.assert_close(v1[2],v2[2],atol=1e-7,rtol=1e-5)
np.testing.assert_array_equal(v2[0],v3[0])
assert v2[1]==v3[1]
torch.testing.assert_close(v2[2],v3[2],atol=0,rtol=0)
torch.testing.assert_close(v2[3],v3[3],atol=0,rtol=0)
torch.testing.assert_close(v2[4],v3[4],atol=0,rtol=0)
tol=read_protocol("oracle_design.json")["probe_loss_tie"]
frozen_metrics,val_timing=timed(lambda:evaluate(raw.response,raw.teacher,v2[0],tol))
new_metrics,new_timing=timed(lambda:fast.evaluate(restored.response,restored.teacher,v3[0],tol))
def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        for x,y in zip(a,b,strict=True): compare(x,y)
    else: np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-10)
compare(frozen_metrics,new_metrics)
assert _selection([frozen_metrics],1e-8)==_selection([new_metrics],1e-8)
files=[k for k in archive.files if k.endswith(f"{spec.scene}-{spec.camera}/z.npy")]
historical={}
if len(files)==1:
    def compact():
        parent=files[0].rsplit("/",1)[0]
        return {k:np.load(archive.root/parent/(k+".npy"),allow_pickle=False) for k in ("z","ac","oracle","counts")}
    hist,hist_time=timed(compact)
    historical=dict(load=hist_time,view=files[0],response_dtype=str(hist["ac"].dtype),
                    counts_equal=bool(np.array_equal(hist["counts"],raw.response.counts)),
                    max_abs_ac_difference=float(np.max(np.abs(hist["ac"]-ac.numpy()))))
atomic_json(out/"CPU_GPU_BENCHMARK.json",dict(status="REAL_MATCHED_KERNEL_SCREEN",
    limitations=["shared CPU Pod with continuing formal queue","one real trajectory and one optimizer update",
                 "same Phase II inputs for v1 mathematics; historical cache assessed separately",
                 "P1-P3 isolated complete benchmarks and P4 GPU pending"],
    track=f"{spec.scene}/{spec.camera}",features=len(raw.teacher),input_exact=True,
    derivative_exact_for_cache=True,optimizer_exact_for_cache=True,validation_selection_equal=True,
    original_archive_load=load_time,exact_cache_write=cache_write,exact_cache_read=cache_read,
    cache_bytes=sum(q.stat().st_size for q in cache_path.glob("*.npz")),
    standardization=x_time,validation_old=val_timing,validation_new=new_timing,
    loss_absolute_difference_v1=abs(v1[1]-v2[1]),model_v1=v1[5],model_rc1=v2[5],model_exact_cache=v3[5],
    historical_compact=historical,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
