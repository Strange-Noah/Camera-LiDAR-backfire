"""Verify immutable ABC-v1.1 receipts and reconstruct logical keys. No submission."""
from runtime11 import *
from collections import Counter
import csv
P=Path(__file__).resolve().parent
def collect():
 ref=load(P/'snapshot.json'); snap=get(ref);reg=get(snap['registered'])
 assert snap['locked'] and reg['config']==json.loads(json.dumps(CFG)) and all(sha(v.encode())==reg['code_sha256'][k] for k,v in reg['code'].items())
 def fetch(label):
  x=get(snap['closed'][label])
  if x['stage'] in ('original','controlled'):
   d=get(x['entry'])
   assert x['status']=='COMPLETE' and not x['failed'] and d['id']==x['end']['id']
   assert d['registration']==snap['registered'] and d['code']==x['end']['code']==reg['code_sha256']
   for k,v in x['accepted'].items():assert d['keymap'][k.split('/')[1]]==v['key']
   x['worker_id']=d['id']
  return label,x
 with ThreadPoolExecutor(5) as pool:batches=dict(pool.map(fetch,sorted(snap['closed'])))
 units={};observed=[];blocks={};history=[]
 for label,b in batches.items():
  status=b['status'];assert status in ('COMPLETE','CANCELLED','NO_RUN_EVIDENCE','ERROR')
  history.append(dict(batch=label,stage=b['stage'],status=status,n=len(b['accepted']),missing=len(b['failed']),start=(b['end'] or {}).get('started'),end=(b['end'] or {}).get('end'),readback=b['at'],receipt=snap['closed'][label]['sha256']))
  for k,v in b['accepted'].items():
   assert k not in units and snap['accepted'][k]==v['ref'];units[k]=label
   stage,part=k.split('/')
   if stage not in ('A','B','C','original','controlled'):continue
   i=int(part.split('_')[0]);t=stage in ('original','controlled')
   assert hashid(reg['inputs'][str(i+84*t)][0]['track']['tokens'])==v['proof']['sequence']
   for q in v['proof']['events']:observed.append(('validation' if t else 'inner',i,q['e'],q['repeat'],q['method']))
   if t:blocks[k]=dict(label=label,id=b['worker_id'],key=v['key'],events=hashid(v['proof']['events']))
 assert units.keys()==snap['accepted'].keys()
 expected_units={k+'/'+str(p) for k,g in graph().items() for p in g['parts']}
 assert not units.keys()-expected_units
 diff=set(expected())-set(observed)
 assert not set(observed)-set(expected()) and not [k for k,v in Counter(observed).items() if v>1]
 for name,rows in [('coverage_missing',sorted(diff)),('coverage_observed',sorted(observed))]:
  with (P/(name+'.csv')).open('w') as f:
   w=csv.writer(f,lineterminator='\n');w.writerow(['split','track','event','repeat','method']);w.writerows(rows)
 with (P/'batches.csv').open('w') as f:
  w=csv.DictWriter(f,list(history[0]),lineterminator='\n');w.writeheader();w.writerows(history)
 dump(P.parent/'abc_val_private',blocks)
 a=dict(snapshot=ref,registration=snap['registered'],test_locked=True,execution_commit=snap['publication']['sha'],units=len(units),pending=len(expected_units)-len(units),accepted_by_stage=Counter(k.split('/')[0] for k in units),closed=Counter(b['status'] for b in batches.values()),active=list(snap['sessions']),expected=len(set(expected())),observed=len(observed),missing=len(diff),unexpected=0,duplicate=0,validation=Counter('hold' if m=='Hold' else 'controlled' if e else 'original' for sp,i,e,r,m in observed if sp=='validation'))
 print(a)
 (P/'audit.json').write_text(json.dumps(a,indent=2)+'\n')
if __name__=='__main__':collect()
