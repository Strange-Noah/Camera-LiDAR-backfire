"""Derive Train-inner A only from the verified private ABC-v1.1 readback.
Run with ABC-v1.1 in PYTHONPATH, OCAMO_ENDPOINT and the approved R2 profile.
Arguments: private continuation reference JSON, empty output directory.
"""
import sys,csv,statistics,collections
from runtime11 import *
from readback11 import check
import gzip,math
def avg(x):
 x=[i for i in x if i!=None]
 return statistics.mean(x) if x else None
def group(rows,by):
 out=collections.defaultdict(list)
 for r in rows:out[tuple(r[k] for k in by)].append(r)
 return out
def write(name,z):
 with (dest/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(z[0]),lineterminator='\n');w.writeheader();w.writerows(z)
def aggregate(rows):
 d=dict(n=len(rows))
 for f in ['stable','active','preserved','confirm','held']:
  v=[q[f] for q in rows if q[f]!=None]
  d[f+'_yes']=sum(v) if v else None;d[f+'_applicable']=len(v)
 for f in ['cap','A','E','fresh_rate','move_rate','maximum','good']:
  d[f]=avg(q[f] for q in rows)
 for f in ['harm','moves','exits','inside','keep','missing','fresh']:
  d[f]=sum(q[f] for q in rows) if rows[0]['method']!='Hold' else None
 return d
def main(data,scenes):
 rows=[]
 for k,v in sorted(data.items()):
  if not k.startswith('A/'):continue
  i=int(k.split('/')[1]);x=v['proof']
  for y in x['events']:
   e=y['e'];m=y['method'];score=y['score']
   band='original' if not e else 'zero' if e==1 else 'half' if e<8 else 'five'
   rows.append(dict(scene=scenes[str(i)],track=i,event=e,band=band,method=m,repeat=y['repeat'],sha256=v['ref']['sha256'],**dict(sorted(score.items()))))
 assert len(rows)==1512 and {(q['track'],q['event'],q['method'],q['repeat']) for q in rows}=={(i,e,m,0) for i in range(72,84) for e in range(14) for m in A+['Hold']}
 write('event_metrics',rows)
 full=[]
 for keys,name in [(['method','band'],'main'),(['method','band','scene'],'by_scene'),(['method','band','scene','track'],'by_track')]:
  table=[dict(zip(keys,k))|aggregate(z) for k,z in sorted(group(rows,keys).items())]
  write(name,table)
  if name=='main':full=table
 pairs=[]
 for (i,e),rs in sorted(group(rows,['track','event']).items()):
  for c in rs:
   m=c['method']
   if m=='Hold' or m.endswith('A0'):continue
   ref=next(v for v in rs if v['method']==m[:2]+'-A0')
   pairs.append({k:c[k] for k in ['scene','track','band','event','method']}|dict(parent=ref['method'])|{k:c[k]-ref[k] if None not in (c[k],ref[k]) else None for k in ['stable','cap','active','preserved','confirm','held','A','E','risk','move_rate','fresh_rate']})
 write('paired_deltas',pairs)
 for keys,name in [(['method','parent','band','scene','track'],'d_track'),(['method','parent','band','scene'],'d_scene'),(['method','parent','band'],'d_mean')]:
  metrics=['stable','cap','active','preserved','confirm','held','A','E','risk','move_rate','fresh_rate']
  pairs=[dict(zip(keys,k))|{m:avg(q[m] for q in z) for m in metrics} for k,z in sorted(group(pairs,keys).items())]
  write(name,pairs)
 for m in A+['Hold']:
  w={z['band']:z for z in full if z['method']==m}
  print(m,' '.join(str([w[b][k] for k in ks]) for b,ks in [('original',['stable_yes','stable_applicable','active_yes','active_applicable']),('zero',['active_yes']),('half',['active_yes']),('five',['stable_yes'])]),' '.join('%.3f/%.3f/%.3f'%(w[b]['cap'] or 0,w[b]['A'],w[b]['E']) for b in ['original','five']),w['five']['harm'],w['five']['moves'])
def train_models(pkg):
 out=[]
 for s,v in sorted(pkg.items()):
  assert v['seed']==s and v['family']=='B'
  assert [a[:2] for a in v['history']]==[[i,j] for i in range(8) for j in range(90)]
  for i in range(8):
   block=v['history'][i*90:(i+1)*90]
   assert all(math.isfinite(a[2]) and math.isfinite(a[3]) and a[4]==1760 for a in block)
   out.append(dict(seed=s,epoch=i+1,steps=len(block),mean_loss=avg(x[2] for x in block),mean_grad_norm=avg(x[3] for x in block),candidate_rows=sum(x[4] for x in block)))
 assert len(out)==40
 write('trainB_epochs',out)
if __name__=='__main__':
 reference=load(sys.argv[1]);dest=Path(sys.argv[2]);dest.mkdir(exist_ok=True)
 snap=get(reference);u=check(reference)
 assert not u['coverage_diff']['unexpected'] and not u['coverage_diff']['duplicate']
 data={k:v for b in snap['closed'].values() for k,v in get(b)['accepted'].items() if k.startswith('A/')}
 main(data,get(snap['registered'])['scenes']['inner'])

 train_models({s:json.loads(gzip.decompress(read(snap['accepted']['trainB/'+str(s)])))['result'] for s in SEEDS})
