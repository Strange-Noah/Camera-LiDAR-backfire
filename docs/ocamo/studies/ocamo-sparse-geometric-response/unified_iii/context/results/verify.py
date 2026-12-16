"""Read-only audit of six private batches and restored tables in the existing control environment."""
from matrix import *
from collections import Counter
import gzip
def audit():
 old=load('ctx/latest');c=get(old)
 fit=value('fit',0)
 jobs={}; rows=[]
 for k,w in c['work'].items():
  d=get(w['entry']);src=get(d['sources']);end=json.loads(raw(d['keys']['receipt']))
  assert end==w['end'] and not end['errors'] and end['code']==d['code']=={n:sha(s.encode()) for n,s in src['code'].items()}
  assert w['complete'] and set(d['keymap'])==set(w['accepted'])==set(end['done']) and not w['pending']
  assert 'COMPLETE' in w['release']['terminal'] and 'deleted successfully' in w['release']['removed']
  assert len(src['jobs'])==len(d['keymap'])
  labels=Counter()
  for a,inputs in src['jobs']:
   key=str(a.get('index',a['i']));ref=w['accepted'][key]
   assert ref==dict(key=d['keys'][key],**end['done'][key])
   x=value(k,key)
   assert x['batch']==d['id'] and x['key']==a['key']==d['keymap'][key] and x['code']==d['code'] and x['i']==a['i']
   assert ref==load(base/k/(key+'.verified'))
   labels[a['stage']]+=1
   if k in ['natural','short','fixed']:
    assert x['input']==T[x['i']]['tokens'] and len(set(x['input']))==40
    assert a['models']==({} if a['stage']=='native' else fit['models'])
    assert sorted(hashid(t['a']) for t in x['cases'])==sorted(map(hashid,a['conditions']))
    assert len(x['cases'])==len(set(map(hashid,a['conditions'])))
    rows.append((k,key,ref))
  jobs[k]=dict(stage=dict(labels),source=d['sources'],batch=w['entry'],checked=len(d['keymap']),elapsed_s=end['end']-end['started'],expires=d['expiry'])
  print(k,labels)
 def check(row):
  k,key,ref=row
  assert read(ref)==(base/k/(key+'.gz')).read_bytes()
 with ThreadPoolExecutor(4) as pool:list(pool.map(check,rows))
 assert len(rows)==96
 tables=get(load(base/'tables.ref'))
 for n,v in tables['assets'].items():assert gzip.decompress(read(v))==(base/n).read_bytes()
 return dict(prior=old,jobs=jobs,native_ms=tables['B_O_ms'],tables=load(base/'tables.ref'),sha_rechecked=len(rows),locked=c['locked'])
if __name__=='__main__':dump('closure16/audit',audit())
