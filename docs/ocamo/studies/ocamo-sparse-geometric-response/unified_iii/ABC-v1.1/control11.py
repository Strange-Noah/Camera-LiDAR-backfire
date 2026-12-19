"""Private OCaMo CLI host. Run from the approved temporary controller root."""
from submit11 import *
from plan11 import *
import fcntl,datetime,traceback,statistics,math
S=D/'src';PREFIX='ABC-v1.1/'
def iso():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic(p,v):
 q=p.with_suffix('.new');dump(q,v);os.replace(q,p)
def sources():
 code=load('ls11/fit.src')['code'].copy()
 code['lsclock.py']=Path('ls11/lsclock.py').read_text()
 code['clocks.py']=code['clocks.py'].replace('NS(pts=pts,ids=ids','NS(image=image,pts=pts,ids=ids')
 for name in ['legal11','learn11','worker11','judge11','statistics11','verify11','plan11']:
  code[name+'.py']=(S/(name+'.py')).read_text()
 for k,v in code.items():compile(v,k,'exec')
 return code
def freeze():
 from jobs import audit,TR,T
 assert not (D/'registration').exists()
 p=load('ls11/review.latest');assert get(p)['publication']['commit']==BASE
 assert sha((S/'PROTOCOL.md').read_bytes())==PROTOCOL
 images=load(D/'image.refs');src=sources();inputs={}
 scenes={}
 for idx in range(108):
  train=idx<84;i=idx if train else idx-84
  a,refs=audit(i,train)
  split='fit' if idx<72 else 'inner' if train else 'validation'
  tr=a['track'];scenes.setdefault(split,{})[str(i)]=sorted(set(t['scene'] for t in (TR if train else T))).index(tr['scene'])
  assert len(set(tr['tokens']))==40 and tr['partition']==('train' if train else 'validation')
  if train:
   refs={k:v for k,v in refs.items() if k in ('geometry','norm','fit') or k.startswith('x')}|images[i]
   assert len(refs)==83
  else:
   refs={k:v for k,v in refs.items() if k in ('geometry','norm','fit','gate','warmim','warmpc') or k.startswith(('im','pc'))}
   assert len(refs)==86
  assert all(len(v['sha256'])==64 and v['bytes']>0 for v in refs.values())
  inputs[str(idx)]=[a,refs]
 groups=[set(z['scene'] for z in ts) for ts in (TR[:72],TR[72:],T)]
 assert sum(map(len,groups))==len(set.union(*groups))==18
 reg=dict(config=CFG,parent=p,graph=graph(),scenes=scenes,coverage=check_plan(),inputs=inputs,indexes=load(D/'index.hashes'),
    files={f.name:f.read_text() for f in S.iterdir() if f.is_file()},code=src,
    runner=dict(bootstrap='derived from authorized LS bootstrap, stored in each sources receipt'))
 for key in ('files','code'):
  reg[key+'_sha256']={k:sha(v.encode()) for k,v in reg[key].items()}
 ref=persist(PREFIX+'REGISTRATION',reg)
 assert get(ref)['code_sha256']==reg['code_sha256']
 dump(D/'workers',src);dump(D/'inputs',inputs);dump(D/'scenes',scenes)
 dump(D/'registration',ref);print(ref)
def item(stage,part,records):
 part=str(part);i=0;refs={};a={}
 def ref(k,j):return records[k+'/'+str(j)]['ref']
 def sensor(n):
  global _registry
  if '_registry' not in globals():_registry=load(D/'inputs')
  return copy.deepcopy(_registry[str(n)])
 if stage in ('check','identity','A','B','C','negative','base','mine','original','controlled'):
  if stage=='check':
   a,v=sensor(0);a['count']=2
   refs={k:x for k,x in v.items() if k in ('geometry','norm','fit','im0','im1','x0','x1')}
  elif stage in ('original','controlled'):
   i,e,k=map(int,part.split('_'));a,refs=sensor(i+84);a.update(e=e,repeat=k)
  elif stage=='mine':
   s,i=map(int,part.split('_'));a,refs=sensor(i);a['seed']=s;refs['B'+str(s)]=ref('trainB',s)
  else:
   n=int(part);a,refs=sensor(n);i=a['i']
  if stage in ('negative','B','original','controlled'):
   for s in SEEDS:refs['B'+str(s)]=ref('adapt',s)
  if stage=='negative':refs['positive']=ref('B',i)
  if stage in ('C','original','controlled'):
   for s in SEEDS:refs['C'+str(s)]=ref('trainC',s)
 elif stage in ('trainB','trainC','adapt'):
  a['seed']=int(part);refs={'b'+str(n):ref('base',n) for n in range(72)}
  if stage=='adapt':
   refs.update({'h'+str(n):ref('mine',part+'_'+str(n)) for n in range(72)})
   refs['prior']=ref('trainB',part)
 elif stage=='summary':
  a['scenes']=load(D/'scenes')
  refs={k.replace('/','_'):v['ref'] for k,v in records.items() if k.split('/')[0] in ('A','B','C','original','controlled','negative','trainB','adapt','trainC')}
 else:raise KeyError(stage)
 return a|dict(stage=stage,index=part,i=i),refs

def states():
 records={};active={};history={}
 for path in sorted(D.glob('*/receipt')):
  label=path.parent.name;d=load(path)
  if not (path.parent/'release').exists():active[label]=d
  else:
   info=load(path.parent/'release');history[label]=info
   for k,v in info['accepted'].items():
    assert k not in records;records[k]=v
 return records,active,history
def reconcile_ambiguous(path,d):
 # Only a failed push, after the original backoff. No replay when identity is unclear.
 if not (path/'uncertain').exists() or (path/'push').exists():return False
 q=load(path/'uncertain')
 if time.time()-q['time']<360:return False
 if 'quota' in q['reason']:return False
 # A 429 alone is not proof of either admission or absence. Wait both backoffs,
 # check this account's runs, object prefix and the exact kernel before release.
 if '429' not in q['reason'] and any(t in q['reason'] for t in ('limit','concurrent','exceeded','too many','maximum')):return False
 recent=cli('kernels','list','--mine','--page-size','100','--sort-by','dateRun')
 old=[x for x in sorted(D.glob('*/receipt'),reverse=True) if (x.parent/'push').exists()]
 if not any(load(x)['id'] in recent for x in old) or d['id'] in recent:return False
 if '429' in q['reason']:
  previous=sorted((load(x)['id'] for x in old),key=lambda v:int(v.rsplit('-',1)[1]))
  if not previous or previous[-1] not in recent:return False
  if get(d['entry'])['keymap']!=d['keymap']:return False
 if listing(PREFIX+'runs/'+d['id']+'/'):return False
 if cli('datasets','status',d['ds']).splitlines()[-1]!='ready':return False
 try:cli('kernels','files',d['ds'][:-6])
 except RuntimeError as e:
  if not any(i in str(e) for i in ('403','404','Permission')):return False
 else:return False
 if listing(PREFIX+'runs/'+d['id']+'/'):return False
 info=dict(status='NO_RUN_EVIDENCE',entry=d['entry'],end=None,accepted={},failed=list(d['keymap']),stage=d['stage'],at=time.time(),cause=q,listing_digest=sha(recent.encode()))
 ref=persist(PREFIX+'READBACK',info)
 assert 'deleted successfully' in cli('datasets','delete','-y',d['ds'])
 atomic(path/'removed',dict(time=iso(),verified=True))
 atomic(path/'release',info|dict(receipt=ref,removed=True))
 return True
def collect(label,d):
 assert d['id'].startswith('ocamo-sgr-abc11-') and d['ds']==owner+'/'+d['id']+'-grant'
 path=D/label
 try:status=cli('kernels','status',d['ds'][:-6]).splitlines()[-1].split('.')[-1].strip(chr(34))
 except RuntimeError as e:
  if any(t in str(e) for t in ('403','404','Permission')) and reconcile_ambiguous(path,d):return True
  raise
 if status not in ('ERROR','CANCELLED','COMPLETE'):
  print(label,status,flush=True);return False
 exists={x['Key'] for x in listing(PREFIX+'runs/'+d['id']+'/')};keys=d['keys']
 end=json.loads(raw(keys['receipt'])) if keys['receipt'] in exists else None
 if end:assert end['id']==d['id'] and end['code']==d['code']
 def check(k):
  if keys[k+'read'] not in exists:
   if keys[k] in exists:raise ValueError('recover persisted partial before retry')
   return None
  m=json.loads(raw(keys[k+'read']));v=dict(key=keys[k],**m['ref'])
  assert m['id']==d['id'] and m['key']==d['keymap'][k] and (not end or m['ref']==end['done'][k])
  h=hashlib.sha256();n=0
  with r.get_object(Bucket=bucket,Key=v['key'])['Body'] as body:
   for chunk in iter(lambda:body.read(1024**2),b''):h.update(chunk);n+=len(chunk)
  assert h.hexdigest()==v['sha256'] and n==v['bytes']
  return dict(ref=v,proof=m['proof'],key=m['key'],entry=d['entry'])
 with ThreadPoolExecutor(4) as pool:checked=dict(zip(d['keymap'],pool.map(check,d['keymap'])))
 accepted={d['stage']+'/'+k:v for k,v in checked.items() if v}
 failed=[k for k,v in checked.items() if not v]
 info=dict(status=status,entry=d['entry'],end=end,accepted=accepted,failed=failed,stage=d['stage'],at=time.time())
 receipt=persist(PREFIX+'READBACK',info)
 if not (path/'removed').exists():
  res=cli('datasets','delete','-y',d['ds'])
  assert 'deleted successfully' in res
  atomic(path/'removed',{'time':iso(),'verified':True})
 atomic(path/'release',info|dict(receipt=receipt,removed=True))
 print(label,status,'accepted',len(accepted),'pending',len(failed),str(end and end['errors'])[:320],flush=True)
 return True

def report(status):
 records,active,hist=states()
 obj=dict(version=V,status=status,registered=load(D/'registration'),publication=load(D/'publication'),updated=iso(),
  sessions={k:v['entry'] for k,v in active.items()},closed={k:v['receipt'] for k,v in hist.items()},
  accepted={k:v['ref'] for k,v in records.items()},locked=True,control_host_required=True)
 ref=persist(PREFIX+'CONTINUATION',obj);atomic(D/'latest',ref);print(status,len(records),ref['sha256'],flush=True)
def admission_limit(history,limit):
 # Keep collecting all earlier sessions, reduce parallelism after reconciled throttles.
 throttles=[v for v in history.values() if v['status']=='NO_RUN_EVIDENCE'
            and isinstance(v.get('cause'),dict) and '429' in v['cause'].get('reason',[])]
 return min(limit,max(1,CFG['provider_parallel_limit']-len(throttles)))

def advance():
 records,active,hist=states()
 changed=False
 issues=[]
 for label,d in active.items():
  try:changed=collect(label,d) or changed
  except (RuntimeError,subprocess.TimeoutExpired) as e:issues.append(e)
 if issues:
  if changed:report('PARTIAL READBACK')
  raise issues[0]
 if changed:report('READBACK')
 records,active,hist=states()
 for k,g in graph().items():
  parts=[str(p) for p in g['parts'] if k+'/'+str(p) not in records]
  if not parts:
   mark=D/('stage_'+k)
   if not mark.exists():
    results={p:v['proof'] for p,v in records.items() if p.startswith(k+'/')}
    if k=='identity':
     assert len(results)==108
     inputs=load(D/'inputs')
     for p,u in results.items():
      a=inputs[p.split('/')[1]][0]
      assert u['sequence']==hashid(a['track']['tokens'])
     assert sum(np_norm(q['reference'])>math.pi/180+1e-10 for z,q in results.items() if int(z.split('/')[1])>=84)==20
    if k=='check':
     pilot=results['check/first']
     atomic(D/'capacity',persist(PREFIX+'CAPACITY',dict(probe=pilot,resources=CFG,admission='Free private CPU only, 4 h per worker, 22 GiB working-set ceiling, max four concurrent, no escalation',timing_frames=1056000)))
    if k=='identity':
     link={}
     for p,u in results.items():
      a=inputs[p.split('/')[1]][0]['track']
      key=hashid([a['scene'],a['camera'],u['images'],u['reference'],u['initial'][0]])
      link.setdefault(key,[]).append(p)
     atomic(D/'overlap',persist(PREFIX+'OVERLAP',dict(physical=link,scenes=18,observations=len({tuple(t) for z in results.values() for t in z['images']}))))
    atomic(mark,persist(PREFIX+'STAGE_'+k,dict(proof=results)))
    report('QUEUE_COMPLETE '+k)
   continue
  if active and (any(d['stage']!=k for d in active.values()) or k=='identity' and not any(v['stage']=='identity' for v in hist.values())):return True
  reserved=[i for d in active.values() for i in d['keymap']];assert len(reserved)==len(set(reserved))
  if k=='controlled':
   phase=lambda p:(int(p.split('_')[2]),int(p.split('_')[1]))
   first=min(map(phase,parts));parts=[p for p in parts if phase(p)==first]
  ready=[]
  for part in parts:
   if part in reserved:continue
   attempts=[v for v in hist.values() if v['stage']==k and part in v['failed']]
   if attempts:
    errors=[err[0] for v in attempts if v['end'] for name,err in v['end']['errors'].items() if name in (part,'bootstrap')]
    if len(attempts)>2 or any(z not in ('TimeoutError','ConnectionError','HTTPError','URLError') for z in errors):
     report('BLOCKED '+k+' '+part);return bool(active)
    if time.time()-max(v['at'] for v in attempts)<CFG['retry_wait_s'][len(attempts)-1]:continue
   ready.append(part)
  if not ready:return True
  pilot=records.get('check/first',{}).get('proof',{})
  times=[v['proof']['elapsed'] for z,v in records.items() if z.startswith(k+'/')]
  bounds=dict(check=1,identity=27,A=3,base=18,trainB=1,mine=24,adapt=1,B=2,negative=3,trainC=1,C=3,original=12,controlled=6,summary=1)
  capacity=bounds[k]
  if pilot:
   assert pilot['rss_kib']<22*1024**2 and pilot['generation']*20<11000
   if k=='base':capacity=min(capacity,max(1,int(11000/(pilot['generation']*32+90))))
  if times:capacity=min(capacity,max(1,int(11000/(max(times)*1.5+60))))
  limit=1 if k in ('check','summary') or k=='identity' and not hist else 4
  if k=='mine':limit=2
  limit=admission_limit(hist,limit)
  # Never replace other tasks while waiting to retry the throttled block.
  cooling=[v for v in hist.values() if v['stage']==k and isinstance(v.get('cause'),dict) and '429' in v['cause'].get('reason',[])]
  if cooling:
   last=max(cooling,key=lambda v:v['at'])
   n=max(sum(v['stage']==k and part in v['failed'] for v in hist.values()) for part in last['failed'])
   if time.time()-last['at']<CFG['retry_wait_s'][min(n,2)-1]:return True
  for _ in range(max(0,limit-len(active))):
   if not ready:break
   subset=ready[:capacity];ready=ready[capacity:]
   label=k.lower()+'-'+str(len(list(D.glob('*/receipt')))).zfill(4)
   if (D/label).exists():raise RuntimeError('unconfirmed submission')
   send(k,[item(k,i,records) for i in subset],label);report('SUBMITTED '+label)
   if k=='identity' and not any(v['stage']=='identity' for v in hist.values()):break
  return True
 report('MACHINE_REVIEW_REQUIRED');return False
def np_norm(q):return math.sqrt(sum(z*z for z in q))
if __name__=='__main__':
 lock=(D/'control.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if sys.argv[1]=='freeze':freeze()
 elif sys.argv[1]=='once':advance()
 elif sys.argv[1]=='start':
  assert load(D/'publication')['verified'] and load(D/'registration')['sha256']==load(D/'publication')['registration']
  with (D/'control.log').open('ab') as log:
   fcntl.flock(lock,fcntl.LOCK_UN)
   print(subprocess.Popen([sys.executable,'-u',__file__,'run'],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True).pid)
 elif sys.argv[1]=='run':
  failed=0
  while True:
   try:
    if not advance():break
    failed=0
   except Exception as err:
    failed+=1
    print(type(err).__name__,[(Path(f.filename).name,f.lineno) for f in traceback.extract_tb(err.__traceback__)[-6:]],flush=True)
    if failed>=3:report('BLOCKED CONTROL');break
    time.sleep([60,300][failed-1]);continue
   time.sleep(120)

