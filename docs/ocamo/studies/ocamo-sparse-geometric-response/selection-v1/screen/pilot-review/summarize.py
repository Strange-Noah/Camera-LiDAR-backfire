"""Reduce the private pilot_review.py report to engineering statistics. No raw row export."""
from pathlib import Path
import json,sys,statistics as st,hashlib
def reduce(raw):
 d=json.loads(raw)
 assert hashlib.sha256(raw).hexdigest()=='7307eca905758e29261baf9baceaf3c14f10b0f08e60e37d4b537e17c46f4410'
 assert len(d['private_rows'])==26
 result={'input_sha256':d['input_sha256'],'groups':{},'paired':{}}
 for name,group in d['strict_by_center'].items():
  s={k:v['median'] if isinstance(v,dict) and 'median' in v else v for k,v in group.items()}
  ids=list(d['private_rows']) if name=='GT' else []
  start={'GT':0,'0.01':1,'0.5':7,'2':13,'5':19,'competitor':25}[name]
  subset=[r['strict'] for r in list(d['private_rows'].values())[start:start+s['n']]]
  for key in ['equal_margin','rms_uniform','min_curve','max_abs_slope']:
   s[key]=st.median(z[key] for z in subset)
  s['min_side_medians']=[st.median(r['min_sides'][i] for r in subset)for i in range(3)]
  s['changed']=sum(r['winner_changed']is True for r in subset)
  s['equal_held_wins']=st.median(r['held_wins']-r['held_change']for r in subset)
  for key,counts in s.get('sign_counts',{}).items():
   assert sum(counts.values())==len(subset)
   eps=float(key)
   assert counts['gt_to_center']==sum(z['equal_margin']>eps and z['weighted_margin']<-eps for z in subset)
  result['groups'][name]=s
 for k,v in d['paired_shift_relaxed_minus_strict'].items():
  a=v['values'];assert len(a)==6
  result['paired'][k]=dict(median=st.median(a),less=sum(x<0 for x in a),equal=a.count(0),more=sum(x>0 for x in a))
 return result
if __name__=='__main__':
 print(json.dumps(reduce(Path(sys.argv[1]).read_bytes()),sort_keys=True,indent=2,allow_nan=False))
