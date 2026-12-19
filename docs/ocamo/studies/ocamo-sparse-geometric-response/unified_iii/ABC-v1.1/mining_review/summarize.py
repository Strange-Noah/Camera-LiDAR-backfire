"""Descriptive statistics on Train-fit. Repeated training seeds do not expand the population."""
import csv,statistics,sys
from pathlib import Path
from collections import Counter
def write(dest,name,rows):
 with (dest/name).open('w',newline='') as stream:
  w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def val(s):
 if not s:return None
 if s in ['True','False']:return s=='True'
 return float(s)
avg=statistics.mean
def build(dest):
 rows=[{k:val(v) for k,v in r.items() if k!='sha256'} for r in csv.DictReader((dest/'per_track.csv').open())]
 assert len({(q['seed'],q['track']) for q in rows})==len(rows)==360
 tracks=[]
 for tr in range(72):
  d=[q for q in rows if q['track']==tr];assert len(d)==5
  assert len({(q['scene'],q['eligible'],q['initial']) for q in d})==1
  far=d[0]['eligible'];endpoint='stable' if far else 'active'
  tracks.append(dict(track=tr,scene=int(d[0]['scene']),requires_recovery=far,metric=endpoint,successes=sum(u[endpoint] for u in d),replicas=len(d),**{f:avg(q[f] for q in d) for f in ('initial','A','E','moves','harm','opportunity','r2','states')}))
 write(dest,'tracks_equal_seed.csv',tracks)
 stats=[]
 for s in sorted(set(t['scene'] for t in tracks))+['all']:
  for far in (True,False):
   d=[v for v in tracks if v['requires_recovery']==far and s in ('all',v['scene'])]
   x=dict(scene=s,metric='stable' if far else 'active',tracks=len(d),**{f'pass_{k}_seeds':sum(v['successes']==k for v in d) for k in range(6)})
   x.update(average_success=avg(q['successes']/5 for q in d) if d else None,**{f:avg(q[f] for q in d) if d else None for f in ('initial','A','E','moves','harm','opportunity','r2','states')})
   stats.append(x)
 write(dest,'scene_counts.csv',stats)
 breakdown=[]
 for far in (True,False):
  for moved in (False,True):
   d=[q for q in rows if q['eligible']==far and bool(q['moves'])==moved]
   breakdown.append(dict(initial_group='outside' if far else 'inside',any_move=moved,replica_tracks=len(d),successes=sum(q['stable' if far else 'active'] for q in d),**{k:avg(q[k] for q in d) for k in ['initial','A','E','opportunity','r2','moves']}))
 write(dest,'movement.csv',breakdown)
 svg=['<svg xmlns="http://www.w3.org/2000/svg" width="880" height="350" viewBox="0 0 880 350" font-family="sans-serif" fill="#1f3647"><rect width="100%" height="100%" fill="#f6f9fb"/><text x="30" y="38" font-size="22" font-weight="bold">B1 before adaptation  /  Train-fit</text><text x="30" y="64" font-size="15">Original starts, 72 tracks, five paired seeds. Different endpoints for the two initial states.</text>']
 for j,seed in enumerate(sorted(set(q['seed'] for q in rows))):
  y=127+j*36
  svg.append(f'<text x="30" y="{y+5}" font-size="15">{int(seed)}</text>')
  for a,(field,label,color) in enumerate([('stable','Stable recovery','#126866'),('active','Active preservation','#874c82')]):
   x=142+355*a;v=[q[field] for q in rows if q['seed']==seed and q[field]!=None]
   if not j:svg.append(f'<text x="{x}" y="100" font-weight="bold">{label}</text>')
   svg.append(f'<rect x="{x}" y="{y-9}" width="252" height="18" fill="#dce6ea"/><rect x="{x}" y="{y-9}" width="{252*avg(v)}" height="18" fill="{color}"/><text x="{x+261}" y="{y+5}">{sum(v)}/{len(v)}</text>')
 svg.append('<text x="30" y="321" font-size="15">43 of 45 preserved track runs had no motion. Every run delivered 40 fresh decisions.</text></svg>')
 assert breakdown[2]['successes']==43 and sum(q['fresh'] for q in rows)==14400
 (dest/'B1.svg').write_text('\n'.join(svg))
if __name__=='__main__':build(Path(sys.argv[1]))
