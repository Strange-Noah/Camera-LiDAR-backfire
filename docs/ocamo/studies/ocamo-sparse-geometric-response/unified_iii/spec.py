import itertools,json,hashlib
from pathlib import Path
def hashid(a):return hashlib.sha256(json.dumps(a,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def cfg(model='F2MLP',p=.025,A=1,solver='O0',engine=0,pool=None,weight='uniform',rule='top',seed=20261130,clock='calls',state='fixed',stress='base'):
 return dict(model=model,p=p,sem='legacy' if A in (1,3) else 'designed',pool=pool or ('all' if A<2 else 'visible'),weight=weight,rule=rule,solver=solver,engine=engine,seed=seed,clock=clock,state=state,stress=stress,kernel='exact10_gauss162',start='unopened observation, edge xy supplied',stop='last valid publish and return',version=1,guard=.001)
P=[.025,.05];seeds=list(range(20261130,20261135));reps=[0,6,12,18]
models=[a+b for a in ['F1','F2','F3'] for b in ['BCE','rank','MLP']]
def matrix(stage,i):
 rep=i in reps
 if stage=='A':
  for m,p,a in itertools.product(models if rep else ['F2MLP'],P,range(4)):
   for b in (['calls',23.165933,50] if m=='F2MLP' else ['calls']):yield cfg(m,p,a,clock=b)
  for p in P:
   for s in seeds:yield cfg('random',p,3,seed=s)
   if rep:
    for r in ['space','dir','region','fill','logdet']:yield cfg(p=p,rule=r)
  yield cfg('visible',1,3)
 if stage=='C':
  for m,p,s,b in itertools.product(['T2','F2MLP'],P,['O0','O1','O2','O3','O4'],['calls',23.165933,50]):
   if m=='F2MLP' and (s=='O0' or (s=='O4' and b=='calls')):continue
   if b!='calls' and s in ('O1','O2'):continue
   yield cfg(m,p,1,s,4 if s=='O4' else 0,clock=b)
 if stage=='B':
  for p in P:
   for e in range(1,5):yield cfg(p=p,solver='O4' if e==4 else 'O0',engine=e)
 if stage=='III':
  for p,w,s in itertools.product(P,['uniform','.1','.5','positive'],['O0','O3']):
   yield cfg('geom',p,3,s,2,weight=w)
  for m in ['full','visible','dense']:yield cfg(m,1,3,engine=2,weight='positive' if m=='dense' else 'uniform',pool='all' if m=='full' else 'visible')
  for m,p in itertools.product(['random','gradient','head'],P):yield cfg(m,p,3,engine=2,weight='.5' if m=='head' else 'uniform')
def registration(tracks,caches):
 return dict(name='SGR UII–III development 20261215',locked=True,base='bb86d6ab178f1759dd48260a7fd981a1b4ad3041',test=False,inputs=hashid(tracks),cache_order=hashid(caches),population=dict(train=84,inner_holdout=[12,13],validation=24,reps=reps,frames=40),schema=dict(raw=[53,14,15,15],expanded=[0,106,134,164],legacy=[106,107,162,167,170],designed=[106,107,164,169,172],f2=[113,114],oldF3=[138,139,140],f3=[140,141,142],legacy_fields=['nearest x px','nearest y px','XJ13 missing','right px','sensitivity px/rad'],design_fields=['nearest x px','nearest y px','camera depth m','d11-d10 px','invalid'],grad='image per px, pose per right rad',missing='zero z; observed indicators appended by block',norm='a1cfbe721cfc304dad5a0a1ef7b2b997fd1ae59241ef519c4f5a5387d913d8a3',ck='40f9329125d45696c043b3fade8c76bb0f8a98220d858825889517b1a441fa96'),precision=[1e-7,1e-8],A={str(i):list(matrix('A',i)) for i in range(24)},B=dict(versions=[0,1,2,3,4],paired=5,seed=1213,arms=['frozen','live'],pop=P,mandatory='ordered IDs, weights, exact losses, ranking and rolling parity before merging'),C=list(matrix('C',0)),D=dict(models=['legacy','F1','F2','F3','F4','visibleIntersect','visibleFill','rolling','D1','D2','D3','D4','head'],D0='F2',seeds=[20261127,20261128,20261129],repeat=['F2','D2','D3','D4'],order='shared seeded trajectory permutation, single update per 40 frames',epochs=4,stop='first, common last, minimum held-out Train objective, tie earlier',optim='AdamW .001 decay .01',width=16,ratios=[.0125,.025,.05,.1],pair=dict(epsilon_deg=.01,margin=.01,temperature=1,coefficient=1,mask='implicit sigmoid mass threshold',pairs='within frame distinct candidates; best versus worse and all usable pairs, mean per frame'),selection='D2 ordered; D3/D4 by Train held scene H,R,-A,-E; D0-D4 two ratios fixed12 and strict23.165933',loss='balanced BCE per nonconstant head; D4 pair only; L5 frozen hidden, bounded .5'),III=list(matrix('III',0)),III_clocks=['calls',23.165933,50],extensions='F2 all four A conditions mandated. III compare L2 hybrid and BCE, pools, ablations, keep both ratios with uniform/weighted x pure/hybrid, Original and full, best dense, repeat 3 cold starts per finalist per budget. Train reference by H,R,-A,-E. Exploratory reps rank H,R,-A,-E,-time. No T2.',slots=[5,10,15,20,23.165933,50],state='strict, fixed credit, period4 14.22/50, dynamic train-only, cap 50 zero start actual debit, jump drift weak repeat',historical_NI=[10000,1213,.95,.05,.1],research_floor=[23,22,1],strict='no overrun or late use, separate tree-ready; unavailable sensor prep precludes certification',resources=dict(cpu=1,concurrent=3,private=True,paid=0,ttl=19800,session_s=14400,buffer=600,python='Kaggle CPU image recorded at execution',pybobyqa='1.5.0',torch='CPU float32 inference; record version',geometry='numpy float64 scipy cKDTree record versions'))
