"""Matched, fixed-budget nonlinear probe on previously accepted feature samples."""
from pathlib import Path
import sys,time
import numpy as np
import torch
from phase_iii.diagnostics import VARIANTS, descriptors, permute, response_statistics
from phase_iii.execution import atomic_json
from phase_iii.networks import ResponsePredictor
from hashlib import file_digest

root,source=map(Path,sys.argv[1:3])
deadline=int(sys.argv[3])
torch.set_num_threads(1)
seed=20261127
epochs=20
batch=1024
def gather(split,n):
    data={}
    assets={}
    for i in range(n):
        p=source/split/f'{i:03}.npz'
        with p.open('rb') as f:assets[p.name]=file_digest(f,'sha256').hexdigest()
        with np.load(p,allow_pickle=False) as r:
            for name in ('X0','XS','XJ','XV','truth','frame','stratum'):
                data.setdefault(name,[]).append(r[name]+40*i if name=='frame' else r[name])
    return {k:np.concatenate(v) for k,v in data.items()},assets
t,tm=gather('train',84)
v,vm=gather('validation',24)
norm={}
for k in ('X0','XS','XJ','XV'):
    z=np.where(np.isfinite(t[k]),t[k],np.nan)
    center=np.nan_to_num(np.nanmean(z,axis=0))
    scale=np.nan_to_num(np.nanstd(z,axis=0),nan=1.)
    norm[k]=(center,np.where(scale>1e-6,scale,1.))
cases=[(x,'direct') for x in VARIANTS]+[(x,c) for x in ('X0','Xphysics','Xnew') for c in ('frame','frame-stratum')]
out={}
for mode,control in cases:
    name=f'{mode}-{control}'
    p=root/'mlp'/f'{name}.json'
    if p.exists():
        import json
        out[name]=json.loads(p.read_text());continue
    if time.time()+90>=deadline or (root/'BUDGET_STOP').exists():raise SystemExit('lease boundary')
    x=descriptors(t,mode,norm)
    y=descriptors(v,mode,norm)
    if control!='direct':
        group=lambda a:a['frame'] if control=='frame' else a['frame']*16+a['stratum']
        x=permute(x,group(t),seed);y=permute(y,group(v),seed)
    x=torch.as_tensor(x,dtype=torch.float32)
    truth=torch.as_tensor(t['truth'],dtype=torch.float32)
    y=torch.as_tensor(y,dtype=torch.float32)
    torch.manual_seed(seed)
    model=ResponsePredictor(x.shape[1])
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    batches=torch.Generator().manual_seed(seed)
    trace=[]
    start=time.monotonic()
    for _ in range(epochs):
        if time.time()+30>=deadline or (root/'BUDGET_STOP').exists():raise SystemExit('lease boundary')
        losses=[]
        for idx in torch.randperm(len(x),generator=batches).split(batch):
            optim.zero_grad(set_to_none=True)
            loss=(model(x[idx])-truth[idx]).square().mean()
            if not torch.isfinite(loss):raise FloatingPointError(name)
            loss.backward();optim.step();losses.append(float(loss.detach()))
        trace.append(float(np.mean(losses)))
    with torch.no_grad():pred=np.concatenate([model(rows).numpy() for rows in y.split(batch)])
    out[name]={'validation':response_statistics(pred,v['truth'],1e-8),'train_objective_by_epoch':trace,
               'wall_s':time.monotonic()-start,'parameters':sum(p.numel() for p in model.parameters())}
    atomic_json(p,out[name])
    atomic_json(root/'LIVE_MLP.json',{'done':len(out),'expected':len(cases),'last':name,'wall_s':out[name]['wall_s']})
atomic_json(root/'MLP_RESULTS.json',{'model':'128-ReLU-128-ReLU-78', 'seed':seed,'epochs':epochs,'batch':batch,
 'train_rows':len(t['truth']),'validation_rows':len(v['truth']),'results':out,'input_asset_sha256':{'train':tm,'validation':vm}})
