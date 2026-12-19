"""Recover scalar training summaries only from independently closed adaptation tasks."""
from runtime11 import *
from summarize import write
import csv, gzip, math, statistics, base64
def recover(folder,ref,complete=True):
 snap=get(ref)
 assert snap['version']=='ABC-v1.1' and snap['locked'] and get(snap['registered'])['config']['protocol']==PROTOCOL
 expected={int(r['seed']):int(r['states']) for r in csv.DictReader((folder/'seeds.csv').open())}
 out=[]
 for seed in SEEDS:
  name=f'adapt/{seed}'
  if name not in snap['accepted']:
   assert not complete
   continue
  item=snap['accepted'][name]
  x=json.loads(gzip.decompress(read(item)))
  y=x['result']; assert x['stage']=='adapt' and x['part']==str(seed) and y['seed']==seed and y['family']=='B'
  assert y['hard_size']==expected[seed]>0 and y['adapted']
  assert len(y['earlier'])==2 and len(y['history'])==360
  assert [a[:2] for a in y['history']]==[[j,k] for j in range(3) for k in range(120)]
  assert all(u[0]==2880 for u in y['counts'])
  prior=json.loads(gzip.decompress(read(snap['accepted'][f'trainB/{seed}'])))['result']
  assert all(prior[k]==y[k] for k in ('mean','std','counts','family','seed'))
  for j,chk in enumerate(y['earlier']+[y['checkpoint']]):
   entries=y['history'][120*j:120*(j+1)]
   assert all(math.isfinite(u[2]) and math.isfinite(u[3]) and u[4]>0 for u in entries)
   out.append(dict(seed=seed,epoch=j+1,unique_hard=y['hard_size'],updates=len(entries),source_frames=2880,hard_visits=4800,loss_mean=statistics.mean(t[2] for t in entries),grad_mean=statistics.mean(t[3] for t in entries),candidate_count=sum(t[4] for t in entries),checkpoint_sha256=sha(base64.b64decode(chk,validate=True)),object_sha256=item['sha256']))
 if complete:assert len(out)==15
 if out:write(folder,'adaptation_epochs.csv',out)
 return len(out)
if __name__=='__main__':print(recover(Path(sys.argv[1]),load(sys.argv[2])))
