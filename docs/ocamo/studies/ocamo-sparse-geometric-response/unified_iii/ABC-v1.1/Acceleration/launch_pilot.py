"""Submit one private, CPU-independent, time-bounded Train-only GPU pilot."""
from control11 import *
import re
P=D/'Acceleration';G=Path('abc_gpu')
def prepare():
 assert not G.exists()
 quota=cli('quota','--csv')
 assert any(row.startswith('GPU,') and float(row.split(',')[2].rstrip('h'))>=1. for row in quota.splitlines())
 rec,ac,h=states();assert len(ac)<=3 and all(d['stage']=='controlled' for d in ac.values())
 reg=get(load(D/'registration'));assert reg['config']['test_locked'] and reg['config']['protocol']==PROTOCOL
 a,v=reg['inputs']['72'];assert a['track']['partition']=='train'
 refs={k:z for k,z in v.items() if k.startswith('im') or k in ('norm','fit','geometry')}|load(D/'pilot_pc')
 refs.update({k:reg['inputs']['84'][1][k] for k in ('gate','warmim','warmpc')})
 assert refs['warmim']['sha256']==reg['inputs']['0'][1]['im0']['sha256']
 refs.update({k:v for k,v in load('ls11/motion.src')['jobs'][0][1].items() if k in ('ego_pose','sample_data','calibrated_sensor')})
 refs.update(B=rec['adapt/'+str(SEEDS[0])]['ref'],C=rec['trainC/'+str(SEEDS[0])]['ref'])
 assert len(refs)==91 and all(z['sha256'] and z['bytes']>0 for z in refs.values())
 a.update(methods=['O','C2-A0','C2-A2','B1','B2','C-N'])
 code=reg['code'].copy()
 code['motion.py']=code['motion.py'].replace("assert t['partition']=='validation'","assert t['partition']=='train' and len(a['tracks'])==1")
 for name in ('gpu_ops.py','pilot.py'):code[name]=(P/name).read_text()
 for n,s in code.items():compile(s,n,'exec')
 boot=(S/'bootstrap').read_text().replace("assert not pathlib.Path('/dev/nvidia0').exists()","assert g['split']=='train'").replace('14400','3600').replace('limit-600','limit-180')
 boot+="\npathlib.Path('/kaggle/temp').mkdir(exist_ok=True)\n"+(P/'device_boot').read_text()
 spec=dict(code=code,boot=boot,job=a,refs=refs,seconds=3600,split='train',parent=load(D/'registration'),seed=SEEDS[0],device='Kaggle free GPU',formal=False,parity=dict(ids='exact',weight=1e-8,loss=1e-8,pose_rad=1e-8,decision='exact'),orders=[0,1,3],micro=[0,1,2,3,4],fixed=12,slot_ms=174.775165,test_locked=True)
 spec_ref=persist(PREFIX+'TRAIN_GPU_PILOT',spec);assert get(spec_ref)==spec
 slug='ocamo-abc11-train-gpu-'+str(int(time.time()));ds=owner+'/'+slug+'-grant'
 labels=['device','input','micro']+[k+'_'+m for k in ('fixed','timed') for m in a['methods']]
 keys={k:root+PREFIX+'pilot/'+slug+'/'+k+'.json.gz' for k in labels};keys['receipt']=root+PREFIX+'pilot/'+slug+'/end.json'
 ttl=5400
 g=dict(id=slug,expiry=int(time.time())+ttl,split='train',job=a,code={n:sha(s.encode()) for n,s in code.items()})
 g['refs']={k:dict(url=r.generate_presigned_url('get_object',Params=dict(Bucket=bucket,Key=v['key'],**rg(v)),ExpiresIn=ttl),headers=rg(v),bytes=v['bytes'],sha256=v['sha256']) for k,v in refs.items()}
 g['readbacks']={k:r.generate_presigned_url('get_object',Params=dict(Bucket=bucket,Key=keys[k]),ExpiresIn=ttl) for k in labels}
 g['outputs']={k:r.generate_presigned_url('put_object',Params=dict(Bucket=bucket,Key=v,IfNoneMatch='*'),ExpiresIn=ttl) for k,v in keys.items()}
 for p in ['grant','kernel']:(G/p).mkdir(parents=True)
 grant=G/'grant/ocamo-grants.json';dump(grant,g)
 body='BATCH_ID='+repr(slug)+'\nGRANT_SHA='+repr(sha(grant.read_bytes()))+'\nCODE='+repr(code)+'\n'+boot
 assert 'X-Amz-' not in body
 compile(body,'pilot','exec')
 m=load(D/'host');m.pop('id_no',None);m.update(id=owner+'/'+slug,title=slug,code_file=slug+'.ipynb',dataset_sources=[ds],enable_gpu=True,enable_tpu=False)
 m.pop('docker_image',None);m.pop('machine_shape',None)
 assert m['is_private'] is True and m['enable_internet'] and m['enable_gpu']
 n=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','name':'python3'},'language_info':{'name':'python'}},cells=[dict(id='train-gpu',cell_type='code',execution_count=None,metadata={},outputs=[],source=body)])
 dump(G/'kernel'/m['code_file'],n);dump(G/'kernel/kernel-metadata.json',m)
 dump(G/'grant/dataset-metadata.json',dict(id=ds,title=slug+' grant',licenses=[dict(name='other')]))
 entry=dict(id=slug,ds=ds,expiry=g['expiry'],spec=spec_ref,keys=keys,notebook_sha=sha(body.encode()),start=time.time())
 entry['archive']=persist(PREFIX+'PILOT_LAUNCH',entry);dump(G/'entry',entry)
 print(spec_ref,entry['archive'],flush=True)
 cli('datasets','create','-p',str(G/'grant'))
 for s in [5,10,20,30,60,90]:
  time.sleep(s)
  try:
   if cli('datasets','status',ds).splitlines()[-1]=='ready':break
  except RuntimeError:continue
 else:raise RuntimeError('grant unavailable')
 grant.unlink()
 assert time.time()+3900<g['expiry']
 dump(G/'sending',dict(time=time.time()))
 res=cli('kernels','push','-p',str(G/'kernel'),'--timeout','3600','--accelerator','NvidiaTeslaT4')
 dump(G/'pushed',dict(digest=sha(res.encode()),time=time.time()))
 print('submitted private GPU pilot',iso(),flush=True)
if __name__=='__main__':prepare()
