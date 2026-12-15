"""Read only verified CPU checkpoints in memory. No fitting and no Validation."""
import io,torch
from pathlib import Path
import numpy as np
import pandas as pd
def extract(tag,content,result):
 ck=torch.load(io.BytesIO(content),map_location='cpu',weights_only=True)
 run,ep=tag.rsplit('_',1)
 assert ck['epoch']==int(ep) and len(ck['history'])==int(ep)
 assert all(k in ck for k in ('optimizer','torch_rng','rng','best','state'))
 assert all(torch.isfinite(t).all() for t in ck['state'].values())
 if ep!='4':return []
 hist=ck['history']
 scores=np.array([np.mean(h['holdout']) for h in hist])
 assert np.isfinite(scores).all() and int(np.argmin(scores))+1==ck['which']
 export=result['head'] if run=='head' else result['models'][run]
 assert all(torch.equal(v,torch.as_tensor(export[k],dtype=v.dtype)) for k,v in ck['best'].items()) and set(export)==set(ck['best'])
 out=[]
 for h in hist:
  grad=np.array(h['grad'])
  assert len(h['holdout'])==12 and len(h['train'])==len(grad)==72 and np.isfinite(grad).all()
  z=dict(model=run,epoch=h['epoch'],selected=int(h['epoch']==ck['which']),train=np.mean(h['train']),held=np.mean(h['holdout']),s=h['seconds'],gradient_mean=grad.mean(),gradient_max=grad.max(),zero_grad=int((grad==0).sum()),score_sd=np.mean([s['sd'] for s in h['stats'] if 'sd' in s]),inactive_heads=sum(s.get('inactive',0) for s in h['stats']))
  for p in ['0.025','0.05']:
   vals=np.array([s[p] for s in h['stats'] if p in s])
   if len(vals):
    for j,name in enumerate(['soft','hard','absolute_mass_error','crowded','saturated']):z[p+'_'+name]=np.mean(np.abs(vals[:,j]))
  out.append(z)
 return out
def table(group,rows):
 p=Path('joint',group+'_curves.csv')
 data=pd.DataFrame([z for v in rows for z in v])
 assert len(data)==(80 if group=='train' else 4)
 data.sort_values(['model','epoch']).to_csv(p,index=False)
