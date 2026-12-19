"""Read-only cross-check. Supply a verified private continuation reference; never submit work."""
from runtime11 import *
from verify11 import exact
from collections import Counter
def check(ref):
 snapshot=get(ref)
 assert snapshot['locked'] and snapshot['version']==V
 reg=get(snapshot['registered'])
 assert reg['config']['protocol']==PROTOCOL and reg['config']['test_locked']
 assert all(sha(body.encode())==reg['files_sha256'][name] for name,body in reg['files'].items())
 expected={(stage,str(part)) for stage,spec in graph().items() for part in spec['parts']}
 seen=set();errors=[];ended={};obs=[];released=[]
 for alias,entry in snapshot['closed'].items():
  batch=get(entry)
  assert batch['status'] in ('COMPLETE','ERROR','CANCELLED','NO_RUN_EVIDENCE')
  if batch['status']=='NO_RUN_EVIDENCE':assert not batch['accepted'] and not batch['end'] and batch['failed'] and batch['listing_digest']
  ended[alias]=batch['status']
  if batch['failed']:errors.append([alias,batch['failed']])
  for name,record in batch['accepted'].items():
   assert record['ref']==snapshot['accepted'][name]
   key=tuple(name.split('/'));assert key not in seen and key in expected;seen.add(key)
   stage,part=key
   if stage not in ('A','B','C','original','controlled'):continue
   v=record['proof']
   if stage in ('original','controlled'):
    i,e,rep=map(int,part.split('_'));idx=84+i;split='validation'
   else:i=idx=int(part);split='inner'
   token_seq=reg['inputs'][str(idx)][0]['track']['tokens']
   assert len(set(token_seq))==40 and v['sequence']==hashid(token_seq)
   for case in v['events']:obs.append((split,i,case['e'],case['repeat'],case['method']))
 observed=Counter(obs);target=set(globals()['expected']())
 missing=target-set(obs);unexpected=set(obs)-target
 return dict(status=snapshot['status'],submitted=snapshot['sessions'],terminal=ended,failed_attempts=errors,received=len(seen),
   pending=sorted(expected-seen),coverage_observed=obs,coverage_diff=dict(missing=sorted(missing),unexpected=sorted(unexpected),duplicate=[k for k,n in observed.items() if n!=1]))
if __name__=='__main__':
 x=check(load(sys.argv[1]));dump(sys.argv[2],x)
 print(x['status'],x['received'],len(x['pending']),len(x['coverage_observed']),{k:len(z) for k,z in x['coverage_diff'].items()})

