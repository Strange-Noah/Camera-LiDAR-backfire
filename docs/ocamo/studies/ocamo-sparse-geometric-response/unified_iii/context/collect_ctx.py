from control import *
import numpy as np
def recover(label):
 folder=Path('ctx')/label;d=load(folder/'receipt')
 try:status=cli('kernels','status',(os.environ['KAGGLE_USERNAME']+'/')+d['id']).splitlines()[-1]
 except Exception:status='unknown'
 keys=d['keys'];exists={x['Key'] for x in listing('runs/'+d['id']+'/')}
 print(label,status,len(exists),flush=True)
 if keys['receipt'] in exists:
  rec=json.loads(raw(keys['receipt']));assert rec['code']==d['code'] and rec['id']==d['id']
  dump(folder/'end',rec);print(len(rec['done']),rec['errors'],flush=True)
 if not any(k+'ok' in keys and keys[k+'ok'] in exists and not (folder/(k+'.verified')).exists() for k in d['keymap']) and keys['receipt'] not in exists:
  if status=='unknown':raise ConnectionError('no status')
  return
 source=get(d['sources'])
 def work(pair):
  a,refs=pair;i=str(a.get('index',a['i']))
  if keys[i+'ok'] not in exists:return
  if (folder/(i+'.verified')).exists():return
  ok=json.loads(raw(keys[i+'ok']));assert ok['key']==a['key'] and ok['id']==d['id']
  ref=dict(key=keys[i],**ok['ref']);b=read(ref);x=json.loads(gzip.decompress(b))
  assert x['code']==d['code'] and x['key']==a['key'] and x['i']==a['i'] and x['batch']==d['id']
  if a['stage'] in ('fit','head'):
   assert set(x['checks'])==set(a['outputs']) and all(z['verified'] for z in x['checks'].values())
   assert len(x['scores'])==6 and all(len(scores)==36 for scores in x['scores'].values())
   assert all(np.isfinite(z['final']) and np.isfinite(z['mean']) for rows in x['scores'].values() for z in rows)
   for k,v in x['checks'].items():
    checkpoint_ref=dict(key=keys[k],bytes=v['bytes'],sha256=v['sha256']);assert read(checkpoint_ref)[:2]==b'PK'
  elif a['stage']=='motion':
   assert x['maximum']<1e-5 and len(x['errors'])==960 and len(x['packets'])==24
  elif a['stage']=='prep':
   assert len(x['diag'])==40 and x['cache']['readback']
   assert all(k['N']>k['valid']>0 and k['candidates']>1 for k in x['diag'])
  elif a['stage']=='response':
   assert 72<=x['i']<84
   want={(k,j,p,g) for k in a['exports'] for j in range(40) for p in (.025,.05) for g in ('hard','soft')}
   assert len(x['rows'])==len(want) and {(v['model']+'_'+str(v['seed']),v['j'],v['p'],v['form']) for v in x['rows']}==want
   assert all(0<=v['correct']+v['ties']<=v['count'] and np.isfinite(v['amplitude']) for v in x['rows'])
  else:
   assert x['input']==T[x['i']]['tokens'] and len(x['input'])==40
   for c in x['cases']:
    for z in c['trace']:
     assert z['returned']>=0 and z['cpu_total']>=0
     if c['a']['model']=='O':
      assert z['calls']==z['physical']==(7 if z['accepted'] else 0) and z['budget'] is None and z['parity']
     if z['fresh']:assert 0<=z['publication']<=z['returned']

  assert sorted(hashid(c['a']) for c in x['cases'])==sorted(map(hashid,a['conditions']))
  for c in x['cases']:
   assert [z['j'] for z in c['trace']]==list(range(40))
   for j,z in enumerate(c['trace']):
    assert np.isfinite(z['theta']).all() and np.array_equal(z['before'],[0]*3 if j==0 else c['trace'][j-1]['theta'])
    assert z['calls']==len(z['trials']) and (not z['fresh'] or z['budget'] is None or z['publication']<=z['budget'])
    if not z['fresh']:assert z['before']==z['theta']
  if a['stage']=='switch':assert len(x['switch'])==160 and all(np.isfinite(v['lossmax']) and v['saved']<=v['queries'] for v in x['switch'])
  if a.get('audit'):assert len(x['audit'])==80
  assert ref['key']==keys[i] and sha(b)==ref['sha256']
  (folder/(i+'.gz')).write_bytes(b);dump(folder/(i+'.verified'),ref)
  print(i,len(x['cases']),round(x['elapsed'],2),flush=True)
 list(ThreadPoolExecutor(3).map(work,source['jobs']))
 if any('WorkerStatus.'+k in status for k in ['COMPLETE','ERROR','CANCEL']) and (folder/'end').exists() and not (folder/'released').exists():
  assert d['ds']==(os.environ['KAGGLE_USERNAME']+'/')+d['id']+'-grant' and d['id'].startswith('ocamo-sgr-ct-')
  if all((folder/(i+'.verified')).exists() for i in rec['done']):
   ans=cli('datasets','delete','-y',d['ds']);dump(folder/'released',dict(terminal=status,removed=ans.splitlines()[-1]));print('grant removed')
if __name__=='__main__':
 for a in sys.argv[1:]:recover(a)
