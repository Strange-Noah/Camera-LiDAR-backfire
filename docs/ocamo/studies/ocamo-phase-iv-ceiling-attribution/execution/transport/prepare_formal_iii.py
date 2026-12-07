from pathlib import Path
import sys,json,gzip,hashlib,os,time
from concurrent.futures import ThreadPoolExecutor
from botocore.config import Config
from botocore.exceptions import IncompleteReadError, ResponseStreamingError, ReadTimeoutError
from urllib3.exceptions import ProtocolError
from botocore.session import Session
from member_ranges import rows
os.umask(0o077)
d=Path(__file__).parent;v=d/'run';out=Path(os.environ.get('OCAMO_TRACK_DIRECTORY',d/'formal-iii'))
old=d/'inputs' if (d/'inputs/CONTROL.json').is_file() else Path('/private/tmp/ocamo-batch.TLjszm')
b='ocamo-research'
s=Session(profile='r2-ocamo').create_client('s3',region_name='auto',endpoint_url='https://<R2_ACCOUNT_ID>.r2.cloudflarestorage.com',config=Config(signature_version='s3v4',s3={'addressing_style':'path'}))
def sha(b):return hashlib.sha256(b).hexdigest()
def get(key):
 for attempt in range(3):
  try:
   with s.get_object(Bucket=b,Key=key)['Body'] as f:return f.read()
  except (ProtocolError, IncompleteReadError, ResponseStreamingError, ReadTimeoutError):
   if attempt==2:raise
   time.sleep(1+attempt)
freeze_ref=json.loads((v/'freeze-ref.json').read_bytes())
frozen_raw=get(freeze_ref['key'])
assert len(frozen_raw)==freeze_ref['bytes'] and sha(frozen_raw)==freeze_ref['sha256']
assert frozen_raw==(v/'PRETEST_FREEZE.json').read_bytes()
frozen=json.loads(frozen_raw)
assert frozen['status']=='FROZEN' and frozen['historical_test_authorized'] and not frozen['historical_test_results_used_to_freeze']
jr=frozen['joint_engineering_acceptance'];jraw=get(jr['key'])
assert sha(jraw)==jr['sha256'] and json.loads(jraw)['status']=='PASS'
track=int(sys.argv[1]) if len(sys.argv)>1 else 0
mr=frozen['sources']['controls']['HISTORICAL_TEST_PLANNED_MATRIX.json']
cached_matrix=d/'current-HISTORICAL_TEST_PLANNED_MATRIX.json'
raw=cached_matrix.read_bytes() if cached_matrix.is_file() else b''
if sha(raw)!=mr['sha256']:raw=get(mr['key'])
assert sha(raw)==mr['sha256']
plan=json.loads(raw)
assert plan['track_count']==108 and plan['total_banks']==540 and plan['tasks'][track]['track']==track
wanted=plan['tasks'][track]['input_paths']
assert len(wanted)==80
prefix=f"projects/ocamo/phase-iv/formal/{freeze_ref['sha256']}/module-iii/track-{track:03}"
previous=s.list_objects_v2(Bucket=b,Prefix=prefix+'/',MaxKeys=1)
assert previous['KeyCount']==0, 'Historical Test shard already has objects; verify and recover before retry'
duration=int(os.environ.get('OCAMO_TRACK_LIMIT',2400));lease=int(os.environ.get('OCAMO_LEASE',5400))
def grant(ref, path, member=None):
 params={'Bucket':b,'Key':ref['key']};heads={}
 if member:
    params['Range']=heads['Range']=f"bytes={member['offset']}-{member['offset']+member['bytes']-1}"
 raw=member or ref
 return {'path':path,'bytes':raw['bytes'],'sha256':raw['sha256'],'headers':heads,'url':s.generate_presigned_url('get_object',Params=params,ExpiresIn=lease)}
refs=[grant(freeze_ref,'PRETEST_FREEZE.json'),grant(frozen['sources']['original'],'SOURCE.tar.gz')]
for name in ('PROTOCOL.md','PROTOCOL_AMENDMENT.md'):
 refs.append(grant(frozen['sources']['controls'][name],name))
controls=json.loads((old/'CONTROL.json').read_bytes())
exact=('N2/epoch-21.pt','N3/epoch-08.pt','N3/epoch-08.json','STAGE_X_FREEZE.json','STAGE_V_FREEZE.json',
       'A_FORMAL_NORMALIZATION.json','A_FORMAL_N3_MIRROR.json','conditional-training/checkpoints/M2-G/best.pt',
       '2026-11-27-cloud-migration-v1/.manifest.json','2026-11-27-cloud-migration-v1/.complete.json',
       'recovered-calibration-and-geometry.tar','nuscenes/v1.0-trainval/sensor.json',
       'nuscenes/v1.0-trainval/calibrated_sensor.json','nuscenes/v1.0-trainval/sample_data.json')
groups={}
for g in controls['inputs']['groups'].values():
 for member in g['members']:
    if member.endswith(exact):groups.setdefault(g['record']['job_id'],[]).append(member)
assert sum(map(len,groups.values()))==len(exact),groups.keys()
for member in wanted:groups.setdefault(plan['packet_index'][member]['job_id'],[]).append(member)
registry={r['job_id']:r for r in map(json.loads,((old/'ASSET_REGISTRY.jsonl') if (old/'ASSET_REGISTRY.jsonl').is_file() else Path('/private/tmp/ocamo-phase-iv-kaggle.jVSidq/ASSET_REGISTRY.jsonl')).read_text().splitlines()) if r.get('job_id')}
def bind(task):
 jid,files=task;r=registry[jid];m=r['member_manifest'];o=r['object']
 found=rows(get(m['key']),m,o['bytes'],r['format'],set(files));assert found.keys()==set(files)
 return [grant(o,'assets/'+name,part if r['format']=='tar' else None) for name,part in found.items()]
with ThreadPoolExecutor(5) as pool:
 for batch in pool.map(bind,groups.items()):refs.extend(batch)
assert len(refs)==4+len(exact)+len(wanted)
i_prefix=prefix.replace('/module-iii/','/module-i/')
accepted_key=i_prefix+'/FORMAL_MODULE_I_READBACK.json'
accepted_raw=get(accepted_key); previous=json.loads(accepted_raw)
assert previous['status']=='INDEPENDENT_READBACK_COMPLETE' and previous['trajectory']==track and previous['freeze_sha256']==freeze_ref['sha256']
refs.insert(1,grant({'key':accepted_key,'bytes':len(accepted_raw),'sha256':sha(accepted_raw)},'MODULE_I_READBACK.json'))
search_key=prefix.replace('/module-iii/','/module-ii/')+'/FORMAL_MODULE_II_READBACK.json'
search_raw=get(search_key); search=json.loads(search_raw)
assert search['status']=='INDEPENDENT_READBACK_COMPLETE' and search['track']==track and search['freeze_sha256']==freeze_ref['sha256']
refs.insert(2,grant({'key':search_key,'bytes':len(search_raw),'sha256':sha(search_raw)},'MODULE_II_READBACK.json'))
for group in controls['inputs']['groups'].values():
    paths=[p for p in group['members'] if '-1796187406/train/' in p and p.endswith('.npz')]
    if paths:
        refs.extend(bind((group['record']['job_id'],paths)))

prior_inputs={}
for name,ref in previous['artifacts'].items():
 path=Path(name)
 if path.parts[0]=='fixed-matrices' and path.suffix=='.npz':
    task='I-bank-'+path.stem.rsplit('-',1)[-1]; member='matrix.npz'
 elif path.parts[0]=='fixed-matrices' and path.suffix=='.json':
    task='I-bank-'+path.stem.rsplit('-',1)[-1]; member='result.json'
 else: continue
 assert ref['key']==i_prefix+'/'+name or (track==106 and ref['key']==i_prefix+'/attempt-02/'+name)
 target='prior/'+name
 refs.append(grant(ref,target))
 prior_inputs.setdefault(task,{})[member]=target
assert len(prior_inputs)==5 and all(set(x)=={'result.json','matrix.npz'} for x in prior_inputs.values())
stage=plan['tasks'][track]
tasks=[f'III-ceiling-{i:02}' for i in stage['fixed_bank_frames']]+['III-response-test']+[f'extension-{i:02}' for i in stage['fixed_bank_frames']]
assert len(tasks)==11
writes={task:s.generate_presigned_url('put_object',Params={'Bucket':b,'Key':prefix+'/'+(task if task.endswith('.json') else task+'.tar'),'IfNoneMatch':'*'},ExpiresIn=lease)
        for task in tasks+['FORMAL_BATCH_RECEIPT.json']}
batch='ocamo-iv-formal-descriptors-'+str(int(time.time()))
adapter=(d/'module_iii_adapter.py').read_bytes()
runner=(d/'run_formal_iii.py').read_bytes()
obj={'id':batch,'expiry':int(time.time())+lease,'duration':duration,'split':'historical_test','track':track,'inputs':refs,'outputs':writes,
     'module':'MODULE_III','freeze_sha256':freeze_ref['sha256'],'module_i_sha256':sha(accepted_raw),'adapter_sha256':sha(adapter),
     'prior_inputs':prior_inputs,'tasks':tasks,'reused_tasks':[]}
grant_blob=(json.dumps(obj,sort_keys=True)+'\n').encode()
for p in ('grant','kernel','grant-readback'):(out/p).mkdir(parents=True,exist_ok=True)
dataset='mathewzhou/'+batch+'-grant'
(out/'grant/ocamo-grants.json').write_bytes(grant_blob)
(out/'grant/dataset-metadata.json').write_text(json.dumps({'title':batch+' grant','id':dataset,'licenses':[{'name':'other'}]}))
slug='mathewzhou/ocamo-phase-iv-formal-module-iii'
gate=frozen['sources']['controls']['GATES_SCIENCE.py']
gates=get(gate['key'])
assert sha(gates)==gate['sha256']
response=(d/'formal_response.py').read_text()
code=f'BATCH_ID={batch!r}\nGRANT_SHA={sha(grant_blob)!r}\nADAPTER={adapter.decode()!r}\nGATES={gates.decode()!r}\nRESPONSE={response!r}\n'+runner.decode()
compile(code,'formal_ii.py','exec')
(out/'kernel/qualification.ipynb').write_text(json.dumps({'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3'}},'cells':[{'id':'ocamo-formal-descriptors','cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':code}]}))
(out/'kernel/kernel-metadata.json').write_text(json.dumps({'id':slug,'title':'OCaMo Phase IV Formal Module III','code_file':'qualification.ipynb','language':'python','kernel_type':'notebook','is_private':True,'enable_gpu':False,'enable_tpu':False,'enable_internet':True,'dataset_sources':[dataset]}))
rec={'module':'MODULE_III','dataset':dataset,'prefix':prefix,'notebook':slug,'expiry':obj['expiry'],'freeze':freeze_ref,'track':track,'id':batch,
     'adapter_sha256':obj['adapter_sha256'],'runner_sha256':sha(runner),'module_i_sha256':obj['module_i_sha256'],'module_ii_sha256':sha(search_raw),'tasks':tasks,'input_bytes':sum(x['bytes'] for x in refs)}
(out/'public.json').write_text(json.dumps(rec))
print(batch,track,len(refs),len(tasks))
