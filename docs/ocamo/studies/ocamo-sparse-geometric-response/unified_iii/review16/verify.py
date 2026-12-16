from control import *
import pandas as pd, numpy as np
p=Path('joint');out=Path('review16')
state=get(load(p/'latest'));index=get(load(p/'continuation'))
def verify(pair):
 k,v=pair;u=read(v)
 assert gzip.decompress(u)==(p/k).read_bytes()
 return k
print(len(list(ThreadPoolExecutor(5).map(verify,index['summary'].items()))),'summary contents')
def check(entry):
 name,row=entry;rec=get(row['batch']);end=row['terminal'];assert row['released'] and not row['pending'] and not end['errors']
 assert rec['code']==end['code'] and rec['id']==end['id']
 assert set(rec['keymap'])==set(row['checks'])==set(end['done'])
 count=0;traces=0
 for k,v in row['checks'].items():
  assert v['sha256']==end['done'][k]['sha256'] and v['key']==rec['keys'][k]
  b=(p/name/(k+'.gz')).read_bytes();assert sha(b)==v['sha256']
  x=json.loads(gzip.decompress(b));assert x['key']==rec['keymap'][k] and rec['code']==x['code']
  for c in x['cases']:
   assert len(c['trace'])==40 and all(len(f['trials'])==f['calls'] for f in c['trace'])
   traces+=40;count+=1
 return dict(queue=name,items=len(row['checks']),cases=count,frames=traces,terminated=True,temporary_grant_removed=True,elapsed=end['end']-end['started'],source_sha=rec['sources']['sha256'])
q=pd.DataFrame(ThreadPoolExecutor(4).map(check,state['runs'].items()))
print(len(q),q.cases.sum(),q.frames.sum(),q.elapsed.sum()/3600);q.to_csv(out/'execution.csv',index=False)
