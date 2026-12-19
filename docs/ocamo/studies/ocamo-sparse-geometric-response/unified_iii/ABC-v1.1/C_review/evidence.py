from runtime11 import *
from readback11 import check
import csv
from collections import Counter
P=Path(sys.argv[1])
ref=load(P/'snapshot.json');snap=get(ref);reg=get(snap['registered'])
res=check(ref); d=res['coverage_diff']
assert not d['duplicate'] and not d['unexpected']
assert len(res['coverage_observed'])==4344 and len(d['missing'])==26424
with (P/'coverage_missing.csv').open('w') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['split','track','event','repeat','method']);w.writerows(d['missing'])
audit={row['task']:row for row in csv.DictReader(open(P/'readback.csv'))}
seen=[];lag=[]
for label,v in snap['closed'].items():
 if label not in ('original-0062','c-0058','c-0059','c-0060','c-0061','trainc-0056','trainc-0057'):continue
 b=get(v);t=get(b['entry']);assert t['code']==b['end']['code'] and t['id']==b['end']['id']
 assert not b['failed'] and b['status']=='COMPLETE' and not b['end']['errors']
 for k,m in b['accepted'].items():
  assert m['ref']==snap['accepted'][k] and m['key']==t['keymap'][k.split('/')[1]]
  if k not in audit:continue
  assert audit[k]['experiment']==m['key'] and audit[k]['sha256']==m['ref']['sha256']
  i=int(k.split('/')[1].split('_')[0])+(84 if k.startswith('original') else 0)
  tr,files=reg['inputs'][str(i)]
  u=m['proof'];assert hashid(tr['track']['tokens'])==u['sequence']
  for j,pair in enumerate(u['images']):
   assert files['im'+str(j)]['sha256']==pair[0]
   if i>=84:assert files['pc'+str(j)]['sha256']==pair[1]
  seen.append(k)
assert sorted(seen)==sorted(audit)
s=dict(snapshot=ref,registration=snap['registered'],status='PARTIAL',locked=snap['locked'],accepted_units=res['received'],remaining_units=len(res['pending']),observed=len(res['coverage_observed']),coverage_diff={k:len(v) for k,v in d.items()},verified_traces=sorted(seen),attempts=Counter(res['terminal'].values()),batches={k:v for k,v in snap['closed'].items() if k.endswith(('0056','0057','0058','0059','0060','0061','0062'))})
(P/'audit.json').write_text(json.dumps(s,indent=2)+'\n')
print(s['coverage_diff'],len(seen))
