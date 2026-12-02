"""Inference-only N3 response prediction audit on the frozen full Validation population."""
import json,sys,time
from pathlib import Path
import numpy as np
import torch
from phase_ii.common import population
from phase_ii.line_a.exact_cache import ExactTrackCache
from phase_iii.diagnostics import descriptors
from phase_iii.execution import atomic_json,digest
from phase_iii.networks import ResponsePredictor,response_loss
from phase_iii.pilot import matrix

root,prior,stage_s=map(Path,sys.argv[1:4])
deadline=int(sys.argv[4])
result=root/'first-matched-acceptance'/'n3-response-validation.json'
if result.is_file():
    raise SystemExit(0)
torch.set_num_threads(1)
point=root/'N3'/'epoch-01.pt'
closure=json.loads(point.with_suffix('.json').read_bytes())
assert digest(point)==closure['checkpoint_sha256']
model=ResponsePredictor(194)
model.load_state_dict(torch.load(point,weights_only=True)['model'])
model.eval()
normalization={k:tuple(np.asarray(x) for x in v) for k,v in json.loads((root/'A_FORMAL_NORMALIZATION.json').read_bytes()).items()}
cache=ExactTrackCache(prior/'stage-s/exact-cache','Xnew',{
   'phase_ii_module':digest(Path(ExactTrackCache.__init__.__code__.co_filename)),
   'phase_iii_candidate':digest(stage_s)})
def missing():
    raise RuntimeError('full Validation cache required for inference-only audit')
rows=[]
with torch.no_grad():
    for i,item in enumerate(population('validation')):
        if time.time()+45>=deadline or (root/'BUDGET_STOP').is_file():
            raise SystemExit('lease boundary reached')
        track=cache.get(item,missing)
        x=descriptors({'X0':track.x0,**track.modules},'Xnew',normalization).astype(np.float32)
        offsets=np.r_[0,np.cumsum(track.response.counts)]
        for j in range(40):
            span=slice(offsets[j],offsets[j+1])
            p,_=matrix(track.response,span)
            observed=model(torch.from_numpy(x[span]))
            expected=torch.as_tensor(p.T*len(observed)).to(observed)
            err=(observed.double()-expected.double()).square()
            odd,even=err.chunk(2,dim=1)
            active=expected.abs()>1e-8
            rows.append(dict(track=i,frame=j,features=len(observed),balanced_loss=float(response_loss(observed,expected)),
                     odd_squared_error=float(odd.sum()),even_squared_error=float(even.sum()),
                     coefficients_per_half=odd.numel(),sign_correct=int(((observed.sign()==expected.sign())&active).sum()),
                     nontrivial_sign_count=int(active.sum())))
assert len(rows)==960
coeff=sum(r['coefficients_per_half'] for r in rows)
atomic_json(result,{'checkpoint_sha256':closure['checkpoint_sha256'],'rows':rows,
    'odd_rmse':float(np.sqrt(sum(r['odd_squared_error'] for r in rows)/coeff)),
    'even_rmse':float(np.sqrt(sum(r['even_squared_error'] for r in rows)/coeff)),
    'sign_accuracy':sum(r['sign_correct'] for r in rows)/sum(r['nontrivial_sign_count'] for r in rows),
    'frame_balanced_loss':float(np.mean([r['balanced_loss'] for r in rows]))})
