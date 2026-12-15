from registry import *
def send(stage,items,label):
 folder=Path('ctx')/label;folder.mkdir(exist_ok=False)
 for p in ['grant','kernel']:(folder/p).mkdir()
 slug='ocamo-sgr-ct-'+label+'-'+str(int(time.time()))
 ds='mathewzhou/'+slug+'-grant';ttl=19800
 keys={'receipt':root+'runs/'+slug+'/batch.json'}
 files=['spec','core','run','original','physical','sgr_pilot','truncation','isolate']
 files+=['features','metrics']
 if stage=='motion':files+=['motion']
 if stage not in ('prep','motion'):files+=['contextnet','clocks','preselection','motion']
 code={k+'.py':(Path('ctx/'+k+'.py') if Path('ctx/'+k+'.py').exists() else Path('joint/'+k+'.py')).read_text() for k in files}
 g=dict(id=slug,expiry=int(time.time())+ttl,split='train' if stage in ('prep','fit','inner','head','response') else 'validation',jobs=[],code={k:sha(v.encode()) for k,v in code.items()})
 arch=[]
 for a,refs in items:
  a['key']=hashid([a,refs,g['code'],stage]);arch.append([a,refs]);key=str(a.get('index',a['i']));keys[key]=root+'runs/'+slug+'/'+key+'.json.gz';keys[key+'ok']=keys[key]+'.json'
  for extra in a.get('outputs',[]):keys[extra]=root+'runs/'+slug+'/'+extra+'.pt'
  if stage=='prep':keys[key+'cache']=keys[key]+'.bin'
  g['jobs'].append(dict(**a,refs={k:dict(url=r.generate_presigned_url('get_object',Params=dict(Bucket=bucket,Key=v['key'],**rg(v)),ExpiresIn=ttl),headers=rg(v),bytes=v['bytes'],sha256=v['sha256']) for k,v in refs.items()}))
 if stage in ('fit','head'):
  g['checks']={k:dict(url=r.generate_presigned_url('get_object',Params=dict(Bucket=bucket,Key=v),ExpiresIn=ttl),headers={}) for k,v in keys.items() if v.endswith('.pt')}
 if stage=='prep':
  g['checks']={k[:-5]:dict(url=r.generate_presigned_url('get_object',Params=dict(Bucket=bucket,Key=v),ExpiresIn=ttl),headers={}) for k,v in keys.items() if k.endswith('cache')}
 g['outputs']={k:r.generate_presigned_url('put_object',Params=dict(Bucket=bucket,Key=v,IfNoneMatch='*'),ExpiresIn=ttl) for k,v in keys.items()}
 grant=(folder/'grant/ocamo-grants.json');dump(grant,g)
 n=load(next(Path('extend0').glob('*.ipynb')));m=load('extend0/kernel-metadata.json')
 source=''.join(n['cells'][0]['source'])
 boot=source[source.index('import hashlib,io,json,os,pathlib'):source.index("pathlib.Path('/kaggle/temp').mkdir")].replace('1500','14400').replace('limit-120','limit-600').replace('if isinstance(x,np.generic)','if isinstance(x,np.ndarray):return x.tolist()\n    if isinstance(x,np.generic)')+Path('ctx/template').read_text()
 body='BATCH_ID='+repr(slug)+'\nGRANT_SHA='+repr(sha(grant.read_bytes()))+'\nCODE='+repr(code)+'\n'+boot
 compile(body,'job','exec')
 n['cells']=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=body)]
 m.pop('id_no',None);m.update(id='mathewzhou/'+slug,title=slug,code_file=slug+'.ipynb',dataset_sources=[ds])
 assert m['is_private'] and not m['enable_gpu'] and not m['enable_tpu']
 dump(folder/'kernel'/m['code_file'],n);dump(folder/'kernel/kernel-metadata.json',m)
 dump(folder/'grant/dataset-metadata.json',dict(id=ds,title=slug+' grant',licenses=[dict(name='other')]))
 receipt=dict(id=slug,stage=stage,expiry=g['expiry'],ds=ds,keys=keys,code=g['code'],keymap={str(a.get('index',a['i'])):a['key'] for a,v in items},registration=persist('SGR_CTX_REGISTRATION',registration()),sources=persist('SGR_CTX_EXECUTION',dict(code=code,bootstrap=boot,body=sha(body.encode()),jobs=arch)))
 receipt['entry']=persist('SGR_CTX_BATCH',receipt);dump(folder/'receipt',receipt);print(receipt['entry'],flush=True)
 print(cli('datasets','create','-p',str(folder/'grant'))[:150],flush=True)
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
 print(cli('kernels','push','-p',str(folder/'kernel'),'--timeout','14400')[:220],flush=True)
