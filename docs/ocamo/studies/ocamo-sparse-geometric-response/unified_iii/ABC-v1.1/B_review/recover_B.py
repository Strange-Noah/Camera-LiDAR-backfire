"""CPU-only analysis of frozen Train-inner decisions, with no rollout or training."""
from runtime11 import *
from verify11 import exact
import gzip,csv,statistics
from collections import Counter,defaultdict
from statistics11 import group,avg,contrasts
SNAP=dict(key=root+'ABC-v1.1/CONTINUATION_adaf0c7ab23d.json',sha256='adaf0c7ab23d8c1400680cb7ab160ca58d5cdbc7fb2cefceeeab03bcf244b8f8')
def write(name,rows):
 with (P/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def band(e):return 'original' if not e else 'zero' if e==1 else 'half' if e<8 else 'five'
def get_rows():
 snap=get(SNAP);reg=get(snap['registered'])
 assert reg['config']['protocol']==PROTOCOL and snap['locked']
 events=[];diag=[]
 for stage in ('A','B','negative'):
  obj=get(load(P/('STAGE_'+stage+'.json')))['proof']
  exact(obj,[stage+'/'+str(t) for t in range(72,84)])
  for k,v in sorted(obj.items()):
   t=int(v['part']);sc=reg['scenes']['inner'][str(t)];track=reg['inputs'][str(t)][0]['track']
   assert track['partition']=='train' and v['sequence']==hashid(track['tokens']) and len(set(track['tokens']))==40
   if stage=='negative':
    x=json.loads(gzip.decompress(read(snap['accepted'][k])))
    assert x['sequence']==v['sequence'] and x['track']==t
    exact(((z['method'],z['e'],z['j']) for z in x['rows']),itertools.product([f'B1.{s}' for s in SEEDS],range(14),range(40)))
    for r in x['rows']:
     common=all(z in r for z in ['original','actions','shift']) and not r['same']
     diag.append(dict(track=t,scene=sc,e=r['e'],band=band(r['e']),seed=int(r['method'].split('.')[1]),frame=r['j'],n=r['n'],same=r['same'],common=common,**{z+'_'+f:r.get(z,{}).get(f) for z in ('original','actions','shift') for f in ('accuracy','action_ok','gain')}))
    continue
   exact(((q['method'],q['e'],q['repeat']) for q in v['events']),itertools.product(A+['Hold'] if stage=='A' else B,range(14),[0]))
   for q in v['events']:
    s=q['score'];m,_,seed=q['method'].partition('.')
    assert s['eligible']==(q['e']==0 or q['e']>=8)
    if m!='Hold':assert s['moves']+s['keep']+s['missing']==40
    events.append(dict(track=t,scene=sc,e=q['e'],band=band(q['e']),method=m,seed=seed,repeat=q['repeat'],cpu=v['cpu'],**s))
 assert len(events)==3192 and len(diag)==33600
 return events,diag
MET=['stable','cap','active','confirm','held','A','E','risk','move_rate','fresh_rate','precision','gain']
def reduce_rows(data,keys,metrics=MET):
 return [dict(zip(keys,k))|{m:avg(q[m] for q in d) for m in metrics} for k,d in sorted(group(data,keys).items())]
def main(events,diag):
 write('event_metrics',events)
 raw=[]
 for key,d in sorted(group(events,['method','seed','band']).items()):
  row=dict(zip(['method','seed','band'],key));row['events']=len(d)
  for k in ['stable','active','confirm','held']:
   v=[q[k] for q in d if q[k]!=None];row[k+'_num']=sum(v) if v else None;row[k+'_den']=len(v)
  for k in ['moves','keep','missing','fresh','harm','exits','inside']:row[k]=sum(q[k] for q in d) if key[0]!='Hold' else None
  row['no_move']=sum(q['moves']==0 for q in d) if key[0]!='Hold' else None
  row['active_no_move']=sum(q['active'] and q['moves']==0 for q in d) if key[0]!='Hold' and row['active_den'] else None
  row.update({k:avg(q[k] for q in d) for k in ['cap','A','E','fresh_rate','move_rate','precision','gain']})
  raw.append(row)
 write('seed_counts',raw)
 pairs=[]
 for (i,e),d in group(events,['track','e']).items():
  idx={q['method']+('.'+q['seed'] if q['seed'] else ''):q for q in d}
  for m,q in idx.items():
   if not m.startswith('B'):continue
   for ref in contrasts(m):
    p=idx[ref];assert abs(q['initial']-p['initial'])<1e-9
    pairs.append({k:q[k] for k in ['method','band','scene','track','seed','e']}|dict(reference=ref.split('.')[0],same_cpu=q['cpu']==p['cpu'],**{k:q[k]-p[k] if None not in (q[k],p[k]) else None for k in MET}))
 for data,extra,prefix in [(events,[],'main'),(pairs,['reference'],'delta')]:
  k=['method']+extra+['band']
  withseed=reduce_rows(data,k+['seed','scene','track'])
  write(prefix+'_seed_track',withseed)
  byseed=reduce_rows(withseed,k+['seed']);write(prefix+'_seeds',byseed)
  bytrack=reduce_rows(reduce_rows(data,k+['scene','track','e']),k+['scene','track']);write(prefix+'_tracks',bytrack)
  scene=reduce_rows(bytrack,k+['scene']);write(prefix+'_scenes',scene)
  write(prefix,reduce_rows(bytrack,k))
  variation=[]
  for key,d in sorted(group(byseed,k).items()):
   sc=[q for q in scene if tuple(q[j] for j in k)==key]
   for field in MET:
    vals=[v[field] for v in d if v[field]!=None]
    sv=[v[field] for v in sc if v[field]!=None]
    if not vals:continue
    variation.append(dict(zip(k,key))|dict(metric=field,n=len(vals),mean=avg(vals),sd=statistics.stdev(vals) if len(vals)>1 else None,low=min(vals),high=max(vals),negative=sum(q<0 for q in vals),zero=vals.count(0),positive=sum(q>0 for q in vals),mixed=min(vals)<0<max(vals),scene_mixed=min(sv)<0<max(sv),loso_min=min(sv),loso_max=max(sv)))
  write(prefix+'_variation',variation)
 print('paired cells by hardware match',Counter(z['same_cpu'] for z in pairs))
 # Diagnostics compare only the common eligible frames, keeping all omitted counts.
 output=[]
 for key,d in sorted(group(diag,['seed','track','scene','band','e']).items()):
  r=[z for z in d if z['common']]
  output.append(dict(zip(['seed','track','scene','band','e'],key))|dict(total=len(d),valid=len(r),same=sum(z['same'] for z in d),empty=sum(not z['n'] for z in d),**{m:avg(q[m] for q in r) for m in list(d[0])[9:]}))
 write('negative_events',output)
 metrics=list(output[0])[9:]
 byseed=reduce_rows(reduce_rows(output,['band','seed','track'],metrics),['band','seed'],metrics)
 write('negative_seeds',byseed);write('negative',reduce_rows(byseed,['band'],metrics))
 print('common negative frames',sum(r['common'] for r in diag),len(diag))
if __name__=='__main__':
 P=Path(sys.argv[1])
 main(*get_rows())
