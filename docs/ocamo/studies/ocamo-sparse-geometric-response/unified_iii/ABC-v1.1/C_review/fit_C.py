"""Inspect accepted C model envelopes and training logs. Never train from the analysis host."""
from runtime11 import *
import gzip,base64,math,csv,statistics
def write(path,out):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n');w.writeheader();w.writerows(out)
def review(p,ref):
 snap=get(ref);assert snap['locked'] and get(snap['registered'])['config']['protocol']==PROTOCOL
 rows=[];counts=[]
 for seed in SEEDS:
  k=f'trainC/{seed}'
  if k not in snap['accepted']:continue
  v=snap['accepted'][k]
  item=json.loads(gzip.decompress(read(v)))
  x=item['result'];assert x['seed']==seed and x['family']=='C' and item['stage']=='trainC'
  assert len(x['mean'])==len(x['std'])==57 and min(x['std'])>=1e-6
  assert all(math.isfinite(u) for u in x['mean']+x['std'])
  assert [z[:2] for z in x['history']]==[[e,j] for e in range(8) for j in range(90)]
  if not counts:counts=x['counts']
  assert counts==x['counts'] and len(counts)==5 and len(x['earlier'])==7
  for j,c in enumerate(x['earlier']+[x['checkpoint']]):
   b=x['history'][90*j:90*(j+1)]
   assert all(math.isfinite(a[2]) and math.isfinite(a[3]) for a in b)
   assert sum(a[4] for a in b)==sum(a[2] for a in counts)
   rows.append(dict(seed=seed,epoch=j+1,steps=len(b),loss=statistics.mean(a[2] for a in b),gradient_norm=statistics.mean(a[3] for a in b),points=sum(a[4] for a in b),checkpoint_sha256=sha(base64.b64decode(c,validate=True)),artifact_sha256=v['sha256']))
 assert len(set(z['checkpoint_sha256'] for z in rows))==len(rows)
 write(p/'C_epochs.csv',rows)
 write(p/'C_labels.csv',[dict(band=i,states=c[0],nonempty=c[1],valid_points=c[2],positives=c[3],fraction=c[3]/c[2]) for i,c in enumerate(counts)])
 print(len(rows),sum(q[2] for q in counts),sum(q[3] for q in counts))
if __name__=='__main__':review(Path(sys.argv[1]),load(sys.argv[2]))
