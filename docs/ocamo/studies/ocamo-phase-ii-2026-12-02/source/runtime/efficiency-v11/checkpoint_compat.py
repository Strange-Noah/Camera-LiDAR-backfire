from pathlib import Path
import sys
import numpy as np
import torch
from phase_ii.archive import Archive
from phase_ii.common import atomic_json,population
from phase_ii.line_a.cloud import frozen_module,load_track,read_protocol
from phase_ii.line_a.responses import tensor_objective,windows
from phase_ii.line_a.training import features
from exact_cache import ExactTrackCache

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
root=Path(sys.argv[1])
source=root.parent/'a-learning'/'formal'/'A-G0-X0.pt'
checkpoint=torch.load(source,map_location='cpu',weights_only=True)
base=Path('/tmp/ocamo-phase-ii-rc1/base')
model,data=(frozen_module(base,k) for k in ('model','data'))
target=population("train",pilot=True)[0]
raw=load_track(Archive(),target,None,data,'X0')
cache=ExactTrackCache('/tmp/ocamo-release-resume-screen','X0',{'receipt':'existing-g0'})
cache.get(target,lambda:raw)
cached=cache.get(target,lambda:None)
settings=read_protocol('v1_descriptor_preprocessing.json')
scales={'X0':(settings['mean'],settings['std'])}
def update(track):
    x=features(track,'X0',scales)
    m=model.Predictor('M2',x.shape[1])
    m.load_state_dict(checkpoint['model'])
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
    opt.load_state_dict(torch.utils._pytree.tree_map_only(torch.Tensor,lambda v:v.clone(),checkpoint['optimizer']))
    ns=torch.as_tensor(track.response.counts)
    w=m(x,ns)
    loss,_=tensor_objective('G0',w,torch.as_tensor(track.teacher),track.response,windows('Tmix'),frozen_g0=model)
    loss.backward()
    opt.step()
    return (w.detach(),loss.detach(),m.state_dict(),opt.state_dict())
torch.testing.assert_close(update(raw),update(cached),atol=0.,rtol=0.)
atomic_json(root/'EXISTING_G0_CHECKPOINT_COMPAT.json',dict(status='BITWISE_ONE_UPDATE',
       epoch=len(checkpoint['history']),checkpoint=str(source),train_tracks=1,
       validation_replay='pending full Validation population and selection check',
       checkpoint_was_modified=False))
