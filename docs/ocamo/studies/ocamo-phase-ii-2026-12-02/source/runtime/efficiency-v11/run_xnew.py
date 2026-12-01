from pathlib import Path
from time import perf_counter,process_time
import sys,resource
import numpy as np
import torch
from phase_ii.archive import Archive
from phase_ii.common import atomic_json,population
from phase_ii.line_a.cloud import frozen_module,load_track,read_protocol
from phase_ii.line_a.runner import train_module_scales
from phase_ii.line_a.responses import tensor_objective,windows
from phase_ii.line_a.training import features
from exact_cache import ExactTrackCache

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
out=Path(sys.argv[1])
archive=Archive()
t=population('train',pilot=True)[0]
base=Path('/tmp/ocamo-phase-ii-rc1/base')
mods={k:frozen_module(base,k) for k in ('model','data')}
def run(f):
 w,c=perf_counter(),process_time()
 a=f()
 return a,dict(wall=perf_counter()-w,cpu=process_time()-c)
meta=archive.camera_metadata((t,))
raw,cold=run(lambda:load_track(archive,t,meta,mods['data'],'Xnew'))
cache=ExactTrackCache('/tmp/ocamo-exact-xnew-audit-v2','Xnew',{'screen':1})
_,write=run(lambda:cache.get(t,lambda:raw))
cached,read=run(lambda:cache.get(t,lambda:None))
for k in raw.modules: np.testing.assert_array_equal(raw.modules[k],cached.modules[k])
p=read_protocol('v1_descriptor_preprocessing.json')
sc={'X0':(p['mean'],p['std']),**train_module_scales([raw])}
rows={}
for kind in ('R','C'):
 def update(track):
    torch.manual_seed(20261127)
    x=features(track,'Xnew',sc)
    m=mods['model'].Predictor('M2',x.shape[1])
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
    ns=torch.as_tensor(track.response.counts)
    weights=m(x,ns)
    initial=torch.zeros(len(windows('Tmix')),dtype=torch.float64)
    loss,violation=tensor_objective(kind,weights,torch.as_tensor(track.teacher),track.response,
                   windows('Tmix'),initial,mu=1.,frozen_g0=mods['model'])
    loss.backward()
    grads=[p.grad.clone() for p in m.parameters()]
    opt.step()
    return dict(loss=loss.detach(),weights=weights.detach(),gradients=grads,
                parameters=m.state_dict(),optimizer=opt.state_dict(),dual=(initial+violation.detach()).clamp_min(0.))
 a,baseline=run(lambda:update(raw))
 b,staged=run(lambda:update(cached))
 torch.testing.assert_close(a,b,atol=0.,rtol=0.)
 rows[kind]=dict(uncached_input_update=baseline,exact_cached_input_update=staged,bitwise=True)
atomic_json(out/'CPU_XNEW_SCREEN.json',dict(cold_descriptor_and_archive=cold,cache_write=write,cache_read=read,
  rows=rows,cache_bytes=sum(p.stat().st_size for p in cache.root.glob('*.npz')),
  features=len(raw.teacher),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
  scope='single real trajectory, one CPU thread on shared Pod; screening-only single-track Train normalization'))
