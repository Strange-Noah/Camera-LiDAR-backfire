"""Independent receipt checks at readback. Logical axes reconstructed from returned rows."""
from plan11 import *
import math
def exact(actual,expected):
 a=list(actual);b=set(expected)
 if len(a)!=len(set(a)) or set(a)!=b:raise ValueError('coverage difference')
def verify(x,a):
 tag=a['stage'];assert x['key']==a['key'] and x['stage']==tag and x['part']==a['index']
 if 'track' in a:
  assert x['track']==a['i'] and x['sequence']==hashlib.sha256(json.dumps(a['track']['tokens'],separators=(',',':')).encode()).hexdigest()
  assert len(x['images'])==len(x['times'])==a.get('count',40)
 if tag=='check':
  assert x['states']==10 and len(x['parity'])==2 and all(v['loss_diff']==v['coord_diff']==0 for v in x['parity'])
 elif tag=='identity':
  assert len(x['initial'])==(14 if a['i']>=72 or a['track']['partition']=='validation' else 1)
 elif tag=='base':
  exact(((s['j'],s['k']) for s in x['rows']),itertools.product(range(40),range(5)))
  for s in x['rows']:
   assert s['nC']<=s['visible'] and s['positive']<=s['nC'] and s['nB']==len(s['indices']) and len(s['requests'])<=12
 elif tag in ('trainB','trainC','adapt'):
  d=x['result'];assert d['seed']==a['seed'] and d['checkpoint']
  r=3 if tag=='adapt' and d['hard_size'] else 8
  assert len(d['history'])==r*(120 if r==3 else 90) and len(d['earlier'])==r-1
  assert all(row[0]==2880 for row in d['counts'])
 elif tag=='negative':
  exact(((z['method'],z['e'],z['j']) for z in x['rows']),itertools.product([f"B1.{s}" for s in SEEDS],range(14),range(40)))
 elif tag=='summary':assert x['matched']==check_plan()['event_cells']
 else:
  timed=tag in ('original','controlled')
  if timed:
   methods=TIMED+(['Hold'] if not a['repeat'] else []);events=[a['e']]
  elif tag=='mine':
   methods=['B1.'+str(a['seed'])];events=[0]
   assert len(x['pool'])==len(set(q['frame'] for q in x['pool']))
  else:
   methods={'A':A+['Hold'],'B':B,'C':C}[tag];events=range(14)
  exact(((z['e'],z['method'],z['repeat']) for z in x['events']),itertools.product(events,methods,[a.get('repeat',0)]))
  for z in x['events']:
   m=z['method'];rows=z['trace'];assert len(rows)==(0 if m=='Hold' else 40)
   assert math.isfinite(z['score']['A'])
   for j,q in enumerate(rows):
    assert q['arrival']==x['times'][j] and (not j or rows[j-1]['theta']==q['before'])
    assert q['kind'] in ('KEEP','MOVE','NO_RESULT')
    assert (q['available'] is None)==(q['kind']=='NO_RESULT')
    if q['available'] is not None:assert q['available']<=q['done'] and (not timed or m=='O' or q['available']<=CFG['budget_s'])
    if q['kind']!='MOVE':assert q['before']==q['theta']
    assert all(math.isfinite(y) for y in q['theta'])
    if m not in ('C2-Open','O'):assert q['calls']<=12
    if m.endswith('A3'):assert len(q['requests'])<=8
 return True

