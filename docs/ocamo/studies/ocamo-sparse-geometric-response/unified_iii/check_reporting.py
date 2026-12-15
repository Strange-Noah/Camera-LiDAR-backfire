"""Temporary arrays exercise aggregation keys only, never form study evidence."""
import tempfile,json,pandas as pd
from architecture import *
from development import review
with tempfile.TemporaryDirectory() as path:
 root=Path(path)
 rows=[]
 def add(q,a,i):
  rows.append(dict(a,i=i,queue=q,arch=hashid({k:v for k,v in a.items() if k not in ('clock','repeat','origin')}),condition=hashid(a),cpu='mock',scope='pilot' if i in reps else 'extension',confirm=1,held=1,final=0,mean=1,over1=0,coverage=.5,over=1,calls=8,ms95=32,queries=432,change=.1,cross=0,late=0,ms100=55))
 ref=list(training_grid())[0]
 (root/'reference_config.json').write_text(json.dumps(ref))
 for i in range(24):
  if i in reps:
   for x in crossed('D3',1,3):add('pilot',x,i)
   for x in diagnostics():add('evald',x,i)
  else:
   for x in crossed('D3',1,3)[:3]:add('more',x,i)
  for a in [ref,netpick('full',1,clock=50),netpick('original',1,clock=50)]:
   for r in range(3):add('curve%02d'%(i%4),a|dict(origin='tree_ready',repeat=r),i)
  add('events',ref|dict(stress='repeat'),i)
 pd.DataFrame(rows).to_csv(root/'all_metrics.csv',index=False)
 review(root)
 print({f.stem:len(pd.read_csv(f)) for f in root.glob('*.csv')})
 a=pd.read_csv(root/'III_paired.csv');assert len(a)==9 and not a.sensor_certified.any() and not a.strict_measured_clock.any()
 assert len(pd.read_csv(root/'III_interactions.csv'))==4*3*18
