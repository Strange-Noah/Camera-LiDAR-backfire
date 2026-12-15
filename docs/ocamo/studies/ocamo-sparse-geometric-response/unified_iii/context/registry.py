from control import *
from prep import one
from prepare_fit import inputs
def registration():
 tr=[d['scene'] for d in TR];assert not set(tr[:72])&set(tr[72:]) and len(T)==24 and not set(tr)&set(t['scene'] for t in T)
 return dict(scope='Validation only. No Historical Test.',base='c617f4ee368e61b9647f87b65ea186b142b295f1',prior=load('ctx/prior'),train=TR,validation=T,norm=norm,oracle='only Train label',selection='C0-C4: mean held, confirm descending, integrated, final ascending. Train 72..83, calls12 across dense, .025, .05; tie lower index. C5 adds prior EMA to winner. No Validation choice.',training='Corrected F2-7; visible population; original intersect two BCE heads with balanced active classes. avg logits. same UII AdamW .001 decay .01 seed 20261127, four epochs 72 steps each. min held BCE, ties earlier.',context='grid4x3 clip .05 damp max(1e-8,tr*.0001); min3 outside, missing bit; rho .8; bounded lambda .5; Exact10 BOBYQA O0. negative lagged unrelated past alignment diagnostic only.',original='no cutoff; native LogitBoost before update, 10 accepted burn-in, all arrivals, 3 reps; per worker median of three pooled 7-call P95. No cross-host pooling.',gate=load('ctx/filter'),hardware='private Kaggle CPU 1 pinned thread; 14400s/worker; presigned ttl19800; bounded. 4+20 same protocols',budgets=['calls12','B_O if measurable','23.165933','50','5,10,15,20 finalists'],seeds=[20261127,1213],screen='unchanged UIII two-level paired noninferiority, R>=23 H>=22 and independent strict overrun audit; no freeze')
def prep_jobs():
 derived=inputs()[1]
 for i in range(84):
  a,v=one(i);del v['cache'];v['derived']=derived['t'+str(i)]
  a['K']=[d['K'] for d in json.loads(gzip.decompress(Path('joint/frames/'+str(i)+'.gz').read_bytes()))['diag']]
  a['key']=hashid([a,v,'context-prep-v1']);yield a,v
