from pathlib import Path
from time import time,perf_counter
import sys,json
import torch
from phase_ii.archive import Archive
from phase_ii.common import Job,atomic_json,file_digest,population,WorkLimitExceeded
from phase_ii.line_a.cloud import frozen_module,load_track,read_protocol
from phase_ii.line_a.evaluation import evaluate
from phase_ii.line_a.training import features
from phase_ii.line_a.responses import windows,tensor_objective
from phase_ii.line_a.weight_space import projected_descent,starts

root=Path(sys.argv[1]);deadline=int(sys.argv[2])
archive=Archive();base=Path('/tmp/ocamo-phase-ii-rc1/base')
torch.set_num_threads(1)
data,net=(frozen_module(base,k) for k in ('data','model'))
checkpoint=archive.checked('conditional-training/checkpoints/M2-G/best.pt')
weights=torch.load(checkpoint,weights_only=True,map_location='cpu')
checkpoint_hash=file_digest(checkpoint)
pre=read_protocol('v1_descriptor_preprocessing.json')
scales={'X0':(pre['mean'],pre['std'])}
tolerance=read_protocol('oracle_design.json')['probe_loss_tie']
schedule=windows('Tmix');summary={}
def admit():return time()+60<deadline and not (root/'BUDGET_STOP').exists()
for ordinal,spec in enumerate(population('train',pilot=True)):
    if not admit():break
    t=load_track(archive,spec,None,data,'X0',held_out=True)
    with torch.no_grad():
        x=features(t,'X0',scales)
        m=net.Predictor('M2',x.shape[1])
        m.load_state_dict(weights['model'])
        m2=m(x,torch.as_tensor(t.response.counts)).numpy()
    teacher=torch.as_tensor(t.teacher)
    def objective(w):
        if not admit():raise WorkLimitExceeded("provider stop pending")
        x=torch.tensor(w,requires_grad=True)
        value,_=tensor_objective('G0',x,teacher,t.response,schedule,frozen_g0=net)
        gradient,=torch.autograd.grad(value,x)
        return float(value.detach()),gradient.numpy()
    for name,initial in starts(t.teacher,m2,t.response.counts,20261127).items():
        if not admit():break
        job=Job(root/'a-numerical-g0'/f'{ordinal:02}'/name,
                dict(track=spec.tokens,condition=spec.condition,original_checkpoint=checkpoint_hash),
                dict(objective='frozen G0 weight space',max_steps=200,backtracking=20,residual_tolerance=1e-8))
        def run(_):
            fitted,history,reason=projected_descent(objective,initial,t.response.counts,1e-8,200,20)
            return dict(history=history,termination=reason,
                    construction=evaluate(t.response,t.teacher,fitted,tolerance),
                    held_out=evaluate(t.held_out,t.teacher,fitted,tolerance))
        result=job.execute(run)
        summary[f'{ordinal:02}/{name}']={k:result[k] for k in ('status','wall_seconds','cpu_seconds','error') if k in result}
        atomic_json(root/'A0_G0_PROGRESS.json',dict(total_starts=84,source_checkpoint_sha256=checkpoint_hash,
             jobs=summary,scope='construction and held-out oracle-weight audit; no Test'))
