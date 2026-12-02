"""Evaluate missing arms on stored banks; original candidate sets and losses stay frozen."""
import json,sys,time
from pathlib import Path
from collections import defaultdict
import numpy as np
from phase_iii.execution import RealTrack,atomic_json,digest
from phase_iii.geometry import Bank,rotation_error
from phase_iii.teacher import binary
out,prior,base=map(Path,sys.argv[1:4]); deadline=int(sys.argv[4])
final={}
for label,split,num in [('effective','train',12),('d2-d3','validation',24)]:
 for index in range(num):
  stage='landscape' if split=='train' else 'validation'
  target=out/'bank-augmentation'/label/f'{index:02}.json'
  if target.exists(): continue
  tr=RealTrack(split,index,base)
  outrows={}
  for f in (0,9,19,29,39):
   if time.time()+30>=deadline or (out/'BUDGET_STOP').exists():raise TimeoutError("deadline")
   frame=tr.frame(f); j=prior/'queues'/stage/f'{index:02}'/f'{f:02}'/'checkpoint.json'
   state=json.loads(j.read_bytes())['state']
   assert state['status']=='accepted'
   original=state['output']['landscape']
   existing=prior/'queues'/('effective' if label=='effective' else 'validation')/f'{index:02}'/f'{f:02}'
   inp=json.loads((existing/'checkpoint.json').read_bytes())['state']
   assert inp['status']=='accepted' and digest(existing/'weights.npz')==inp['output']['weight_sha256']
   with np.load(existing/'weights.npz',allow_pickle=False) as n:
    np.testing.assert_array_equal(n['feature_ids'],frame['id'])
    if label=='d2-d3':
     w=n['M']; weights={'D2':binary(w),'D3':binary(w+5*(w>=4-1e-6)-5*(w<=1e-6))}
    else:weights={k:n[k] for k in n.files if k not in ('feature_ids','matrix_id')}
   stored=np.asarray(original['candidates'])
   W=np.column_stack(list(weights.values()))
   evaluate=lambda theta:frame['evaluator'].terms(frame['camera'],theta)[1]
   scores=np.vstack([np.stack([evaluate(x) for x in stored[i:i+32]])@W for i in range(0,len(stored),32)])
   terms=np.column_stack((np.asarray(original['losses'])[:,original['methods'].index('Uniform')],scores))
   bank=Bank(W,evaluate);bank.candidates=stored.tolist();bank.losses=terms.tolist()
   metrics=bank.metrics(frame['gt'],tr.tolerance['absolute']*len(frame['id']),tr.tolerance['relative'],0)[1:]
   outrows[str(f)]={'original_bank_sha256':digest(j),'candidate_count':len(stored),
     'frozen_bank_metrics':dict(zip(weights,metrics,strict=True)),'new_loss_columns':dict(zip(weights,scores.T.tolist(),strict=True))}
  atomic_json(target,outrows)
 final[label]={'tracks':num,'banks':num*5}
 atomic_json(out/'BANK_AUGMENTATION_COVERAGE.json',final)
