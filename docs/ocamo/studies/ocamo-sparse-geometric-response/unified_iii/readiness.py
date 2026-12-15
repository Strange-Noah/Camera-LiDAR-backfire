from pathlib import Path
from collections import defaultdict
from spec import *
import gzip,json,numpy as np
def check(base):
 data=defaultdict(dict)
 for entry in base.glob('*/receipt'):
  root=entry.parent;receipt=json.loads(entry.read_text())
  for path in sorted(root.glob('*.verified')):
   x=json.load(gzip.open(path.with_suffix('.gz')))
   data[root.name][x['i']]=x
  print(root.name,len(data[root.name]),len(receipt['keymap']),'released',(root/'released').exists())
 for name in ['repa','repb','frames','exta','repc']:
  if data[name]:print(name,'time',np.round(np.percentile([v['elapsed'] for v in data[name].values()],[50,95]),2))
 print('input checks',sum(len(x['audit']) for x in data['repa'].values()))
 for i,x in sorted(data['repa'].items()):
  print(i,'max dx',max(max(t['legacy']) for t in x['audit']),'cache',max(max(t['legacy_cache']) for t in x['audit'][::2]),'logits',max(m['logit'] for a in x['audit'] for m in a['models'].values()),'changed',sum(m['changed'] for a in x['audit'] for m in a['models'].values()))
 for i,x in data['repb'].items():
  if i not in data['repa']:continue
  u={hashid(c['a']):c for c in data['repa'][i]['cases']}
  d=[max(np.linalg.norm(np.array(y['theta'])-z['theta']) for y,z in zip(c['trace'],u[hashid(c['a']|dict(engine=0))]['trace'])) for c in x['cases'] if c['a']['engine']<4]
  print(i,'max delta',max(d),'loss max',max(t['loss_max'] for t in x['paired']))
if __name__=='__main__':check(Path('joint'))
