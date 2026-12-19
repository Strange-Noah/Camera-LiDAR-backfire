from runtime11 import *
D=Path('abc11')
owner=load('abc11/host')['id'].split('/')[0]
def send(stage,items,label):
 folder=D/label;folder.mkdir(exist_ok=False)
 for p in ['grant','kernel']:(folder/p).mkdir()
 slug='ocamo-sgr-abc11-'+label+'-'+str(int(time.time()))
 ds=owner+'/'+slug+'-grant';ttl=19800
 keys={'receipt':root+'ABC-v1.1/runs/'+slug+'/batch.json'}
 code=load(D/'workers')
 for name,body in code.items():compile(body,name,'exec')
 g=dict(id=slug,commit=load(D/'publication')['sha'],expiry=int(time.time())+ttl,split='train' if stage not in ['original','controlled','summary'] else 'validation',jobs=[],code={k:sha(v.encode()) for k,v in code.items()})
 arch=[]
 for a,refs in items:
  a['commit']=g['commit'];a['reg']=load(D/'registration')['sha256'];a['key']=hashid([a,refs,g['code'],stage]);arch.append([a,refs]);key=str(a.get('index',a['i']));keys[key]=root+'ABC-v1.1/runs/'+slug+'/'+key+'.json.gz';keys[key+'ok']=keys[key]+'.json'
  keys[key+'read']=keys[key]+'.verified.json'
  g['jobs'].append(dict(**a,refs={k:dict(url=r.generate_presigned_url('get_object',Params=dict(Bucket=bucket,Key=v['key'],**rg(v)),ExpiresIn=ttl),headers=rg(v),bytes=v['bytes'],sha256=v['sha256']) for k,v in refs.items()}))
 g['readbacks']={j['index']:r.generate_presigned_url('get_object',Params=dict(Bucket=bucket,Key=keys[j['index']]),ExpiresIn=ttl) for j in g['jobs']}
 g['outputs']={k:r.generate_presigned_url('put_object',Params=dict(Bucket=bucket,Key=v,IfNoneMatch='*'),ExpiresIn=ttl) for k,v in keys.items()}
 grant=(folder/'grant/ocamo-grants.json');dump(grant,g)
 n=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','name':'python3'},'language_info':{'name':'python'}},cells=[]);m=load(D/'host')
 boot=(D/'src/bootstrap').read_text()+(D/'src/template').read_text()
 body='BATCH_ID='+repr(slug)+'\nGRANT_SHA='+repr(sha(grant.read_bytes()))+'\nCODE='+repr(code)+'\n'+boot
 compile(body,'job','exec')
 n['cells']=[dict(id='abc11-cpu',cell_type='code',execution_count=None,metadata={},outputs=[],source=body)]
 m.pop('id_no',None);m.update(id=owner+'/'+slug,title=slug,code_file=slug+'.ipynb',dataset_sources=[ds])
 assert m['is_private'] and not m['enable_gpu'] and not m['enable_tpu']
 dump(folder/'kernel'/m['code_file'],n);dump(folder/'kernel/kernel-metadata.json',m)
 dump(folder/'grant/dataset-metadata.json',dict(id=ds,title=slug+' grant',licenses=[dict(name='other')]))
 receipt=dict(id=slug,stage=stage,expiry=g['expiry'],ds=ds,keys=keys,code=g['code'],keymap={str(a.get('index',a['i'])):a['key'] for a,v in items},registration=load(D/'registration'),sources=persist('ABC-v1.1/EXECUTION',dict(code=code,bootstrap=boot,body=sha(body.encode()),jobs=arch)))
 receipt['entry']=persist('ABC-v1.1/BATCH',receipt);dump(folder/'receipt',receipt);print(receipt['entry'],flush=True)
 cli('datasets','create','-p',str(folder/'grant'))
 # A new private grant can take time to become readable even after a successful create.
 # Probe only our own exact dataset. Never repeat create or push on ambiguous status.
 for wait in (5,8,12,20,30,45,60,90):
  try:
   status=cli('datasets','status',ds).splitlines()[-1]
  except (RuntimeError,subprocess.TimeoutExpired) as e:
   if isinstance(e,RuntimeError) and not any(k in str(e) for k in ('403','404','429','502','503','504','EOF','timed out')):raise
   print('private grant not yet confirmed',label,wait,flush=True)
  else:
   if status=='ready':break
   if status.lower() in ('error','failed'):raise RuntimeError('grant failed')
  time.sleep(wait)
 else:raise RuntimeError('private grant not verified, no push')
 assert time.time()+15000<g['expiry']
 grant.unlink()
 try:res=cli('kernels','push','-p',str(folder/'kernel'),'--timeout','14400')
 except (RuntimeError,subprocess.TimeoutExpired) as error:
  hints=('quota','limit','429','403','400','401','502','503','504','timeout','EOF','concurrent','exceeded','invalid','too many','maximum')
  kind=[s for s in hints if s.lower() in str(error).lower()]
  dump(folder/'uncertain',dict(time=time.time(),reason=kind,kind=type(error).__name__))
  print('push unresolved',label,kind,flush=True)
  raise
 dump(folder/'push',dict(digest=sha(res.encode()),time=time.time()))
 print(label,'push returned',flush=True)
