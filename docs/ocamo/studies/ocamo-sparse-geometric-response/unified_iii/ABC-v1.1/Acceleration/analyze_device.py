"""Independent metrics for a Train-only pilot with synchronized host return."""
from runtime11 import *
import numpy as np, csv, gzip
from scipy.spatial.transform import Rotation as R
P=Path(__file__).resolve().parent
def write(n,z):
 with (P/(n+'.csv')).open('w') as file:
  w=csv.DictWriter(file,list(dict.fromkeys(k for v in z for k in v)),lineterminator='\n')
  w.writeheader();w.writerows(z)
def angle(u,v):return np.degrees((R.from_rotvec(u).inv()*R.from_rotvec(v)).magnitude())
def summarize(ref):
 release=get(ref);record=get(release['readback'])
 assert release['private_grant_removed'] and record['complete']
 spec=get(record['spec']);assert spec['formal']==False and spec['job']['i']==72 and spec['split']=='train' and spec['test_locked']
 def part(name):return json.loads(gzip.decompress(read(record['files'][name])))
 micro=part('micro');assert not micro['errors']
 assert len(micro['rows'])==52
 assert {(v['frame'],v['rep'],v['level']) for v in micro['rows']}=={(i,j,k) for i in (0,10,20,30) for k in range(5) for j in range(1 if k==4 else 3)}
 end=get(record['files']['receipt']);assert end['id']==get(record['launch'])['id']
 assert len(end['parts'])==15
 for k,v in end['parts'].items():
  assert record['files'][k]['sha256']==v['sha256'] and record['files'][k]['bytes']==v['bytes']
 print('wall',end['end']-end['start'],'peak',end['result']['peak'],part('input'))
 assert spec['job']['track']['partition']=='train'
 assert all(spec['code'][k]==v for k,v in get(spec['parent'])['code'].items() if k!='motion.py')
 write('micro',micro['rows'])
 rows=[];frames=[];ratios=[]
 for mode in ['fixed','timed']:
  for m in spec['job']['methods']:
   d=part(mode+'_'+m);assert d['method']==m and d['mode']==mode and not d['errors']
   baseline=d['runs']['0']['trace']
   for k,obj in sorted(d['runs'].items()):
    tr=obj['trace'];assert len(tr)==len(baseline)==40
    assert all(len(q['theta'])==3 and np.isfinite(q['done']) and q['done']>0 for q in tr)
    ms=np.array([q['done']*1000 for q in tr])
    assert not any(mode=='timed' and m!='O' and q['available'] is not None and q['available']>spec['slot_ms']/1000 for q in tr)
    mx=0.;mismatch=0;mxpose=0.;decision=0;common=0
    for j,(a,b) in enumerate(zip(baseline,tr)):
     assert np.isfinite(b['theta']).all() and (b['available'] is None)==(b['kind']=='NO_RESULT')
     assert b['available'] is None or 0<=b['available']<=b['done']
     assert b['calls']==len(b['requests'])<=12
     decision+=int((a['kind'],a['reason'],a['winner'],a['selected'])!=(b['kind'],b['reason'],b['winner'],b['selected']))
     req1,req2=a['requests'],b['requests']
     mismatch+=int(len(req1)!=len(req2) or any(np.max(np.abs(np.array(l[0])-r[0]))>1e-8 for l,r in zip(req1,req2)))
     common+=sum(int(np.max(np.abs(np.array(l[0])-r[0]))<1e-12) for l,r in zip(req1,req2))
     mx=max([mx]+[abs(float(l[1])-float(r[1])) for l,r in zip(req1,req2) if np.max(np.abs(np.array(l[0])-r[0]))<1e-12])
     mxpose=max(mxpose,np.radians(angle(a['theta'],b['theta'])))
     frames.append(dict(mode=mode,method=m,level=k,j=j,kind=b['kind'],reason=b['reason'],calls=b['calls'],ms=ms[j],distance_deg=angle(a['theta'],b['theta']),error_deg=obj['errors_deg'][j],points_ms=b['points']*1000,built_ms=b['built']*1000))
    rows.append(dict(mode=mode,method=m,level=k,n=40,p50=np.median(ms),p95=np.percentile(ms,95),mean=np.mean(ms),total=ms.sum(),front=np.mean([q['built']*1000 for q in tr]),calls=sum(q['calls'] for q in tr),fresh=sum(q['available'] is not None for q in tr),moves=sum(q['kind']=='MOVE' for q in tr),over=sum(ms>spec['slot_ms']),final_deg=obj['final'],max_pose_rad=mxpose,different_decisions=decision,different_requests=mismatch,same_pose_n=common,common_loss_max=mx if common else None))
 for mode in ['fixed','timed']:
  for k in ['0','1','3']:
   for name,factors in [('six_methods_equal_weight',[1]*6)]:
    u=[q for q in rows if q['mode']==mode and q['level']==k];assert len(u)==6
    ratios.append(dict(mode=mode,level=k,scope=name,mean_ms=np.average([x['mean'] for x in u],weights=factors),fresh=np.average([x['fresh']/40 for x in u],weights=factors)))
 write('rollouts',rows);write('frames',frames);write('mix',ratios)
 print('totals',ratios);print('micro',micro['info'])
 print('launch',record['launch'],'release',ref)
if __name__=='__main__':summarize(load(sys.argv[1]))
