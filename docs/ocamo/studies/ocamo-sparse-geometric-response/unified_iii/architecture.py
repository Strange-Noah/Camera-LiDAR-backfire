"""Frozen development decisions. Input observations and scoring live in different processes."""
from spec import *
def netpick(m,p=.025,pool='visible',weight='uniform',s='O0',e=2,seed=20261127,clock='calls'):
 return dict(cfg(m,p,0 if m!='legacy' else 1,s,e,pool=pool,weight=weight,clock=clock),fit_seed=seed)
def training_grid():
 for m in ('D3','D4'):
  for p in P:yield netpick(m,p,clock=50)
 for base in ('full','visible','F2','D2'):
  yield netpick(base,1. if base in ['full','visible'] else .025,'all' if base=='full' else 'visible',clock=50)
def diagnostics():
 for seed in (20261127,20261128,20261129):
  group=['F1','F2','F3','F4','legacy','visibleIntersect','visibleFill','rolling','D1','D2','D3','D4'] if seed==20261127 else ['F2','D2','D3','D4']
  for m,p,b in itertools.product(group,P,['calls',23.165933]):
   yield netpick(m,p,'visible' if m.startswith('visible') else 'all',seed=seed,clock=b)
   if m=='F2' and seed==20261127:yield netpick(m,p,seed=seed,clock=b)
def unique(cases):
 d={hashid(x):x for x in cases};return list(d.values())
def reference(rank):
 def key(r):return (-r['held'],-r['confirm'],r['mean'],r['final'],r['id'])
 leader=min(rank,key=key)
 geom=min([r for r in rank if r['model'] in ('D3','D4')],key=key)
 return geom['model'],leader['id']
def suite(gate,margin,engine):
 def new(m,p,w='uniform',s='O0',pool='visible',base=None):
  x=netpick(m,p,pool,w,s,engine if s=='O0' else (4 if engine==3 else 2))
  if m in ('geom','dense','head'):x['base']=gate
  if pool=='margin':x['margin']=margin
  return x
 base=[]
 for p,w,s in itertools.product(P,['uniform','.1','.5','positive'],['O0','O3']):
  base.append(new('geom',p,w,s))
 for m in ['full','visible','dense']:base.append(new(m,1,'positive' if m=='dense' else 'uniform',pool='all' if m=='full' else 'visible'))
 for m,p in itertools.product(['random','gradient','head'],P):base.append(new(m,p,'.5' if m=='head' else 'uniform'))
 assert len(unique(base))==25
 alt=[new('dense',1,'positive','O3'),new('original',1,s='paper',pool='all')]
 for p,w,s in itertools.product(P,['uniform','.5'],['O0','O3']):alt.append(new('F2',p,w,s))
 for p,pool in itertools.product(P,['all','margin']):alt.append(new('geom',p,pool=pool))
 for p in P:
  for w in ['reverse','permuted']:alt.append(new('geom',p,w))
  if engine==3:alt.append(new('geom',p)|dict(engine=2))
 return unique(base+alt)
def crossed(gate,margin,engine):
 return unique([a|dict(clock=b) for a in suite(gate,margin,engine) for b in ['calls',23.165933,50]])
