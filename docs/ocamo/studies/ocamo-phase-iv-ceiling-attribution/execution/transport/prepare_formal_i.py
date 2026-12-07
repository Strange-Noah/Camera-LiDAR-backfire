from pathlib import Path
import sys,json,gzip,hashlib,os,time
from concurrent.futures import ThreadPoolExecutor
from botocore.config import Config
from botocore.exceptions import IncompleteReadError, ResponseStreamingError, ReadTimeoutError
from urllib3.exceptions import ProtocolError
from botocore.session import Session
from member_ranges import rows
os.umask(0o077)
d=Path(__file__).parent;v=d/'run';out=d/'formal'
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
prefix=f"projects/ocamo/phase-iv/formal/{freeze_ref['sha256']}/module-i/track-{track:03}"
canonical_prefix=prefix
previous=s.list_objects_v2(Bucket=b,Prefix=prefix+'/',MaxKeys=1)
if previous['KeyCount']:
 assert track==106 and os.environ.get('OCAMO_I_UPLOAD_RECOVERY')=='106'
 failure=json.loads(get(prefix+'/FORMAL_BATCH_RECEIPT.json'))
 assert failure['track']==track and failure['freeze_sha256']==freeze_ref['sha256']
 assert failure['status']=='ERROR' and failure.get('exception_type')=='RuntimeError'
 assert 0<len(failure['artifacts'])<51
 prefix+='/attempt-02'
 assert s.list_objects_v2(Bucket=b,Prefix=prefix+'/',MaxKeys=1)['KeyCount']==0

duration=1500;lease=3600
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
outputs=[f'final/{track:03}.json','FORMAL_BATCH_RECEIPT.json']+[f'online-state/{track:03}-{i:02}.npz' for i in range(40)]
outputs.extend(f'fixed-matrices/{track:03}-{i:02}.{ext}' for i in (0,9,19,29,39) for ext in ('json','npz'))
writes={rel:s.generate_presigned_url('put_object',Params={'Bucket':b,'Key':prefix+'/'+rel,'IfNoneMatch':'*'},ExpiresIn=lease) for rel in outputs}
output_readbacks={rel:s.generate_presigned_url('get_object',Params={'Bucket':b,'Key':prefix+'/'+rel},ExpiresIn=lease) for rel in outputs}

batch='ocamo-iv-formal-'+str(int(time.time()))
grant_blob=(json.dumps({'id':batch,'expiry':int(time.time())+lease,'duration':duration,'split':'historical_test','track':track,'inputs':refs,'outputs':writes,'output_readbacks':output_readbacks,'freeze_sha256':freeze_ref['sha256']},sort_keys=True)+'\n').encode()
for p in ('grant','kernel','grant-readback'):(out/p).mkdir(parents=True,exist_ok=True)
dataset='mathewzhou/'+batch+'-grant'
(out/'grant/ocamo-grants.json').write_bytes(grant_blob)
(out/'grant/dataset-metadata.json').write_text(json.dumps({'title':batch+' grant','id':dataset,'licenses':[{'name':'other'}]}))
slug='mathewzhou/ocamo-phase-iv-formal-module-i'
patch=get(frozen['sources']['controls']['FORMAL_MODULE_I_PATCH.py']['key'])
boot=get(frozen['sources']['controls']['FORMAL_MODULE_I_BOOTSTRAP.py']['key'])
assert sha(patch)==frozen['formal_adapter_sha256'] and sha(boot)==frozen['formal_bootstrap_sha256']
code=f'BATCH_ID={batch!r}\nGRANT_SHA={sha(grant_blob)!r}\nFORMAL_PATCH={patch.decode()!r}\n'+boot.decode()
compile(code,'formal.py','exec')
(out/'kernel/qualification.ipynb').write_text(json.dumps({'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3'}},'cells':[{'id':'ocamo-formal-track','cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':code}]}))
(out/'kernel/kernel-metadata.json').write_text(json.dumps({'id':slug,'title':'OCaMo Phase IV Formal Module I','code_file':'qualification.ipynb','language':'python','kernel_type':'notebook','is_private':True,'enable_gpu':False,'enable_tpu':False,'enable_internet':True,'dataset_sources':[dataset],'kernel_sources':[],'competition_sources':[]}))
rec={'dataset':dataset,'prefix':prefix,'canonical_prefix':canonical_prefix,'notebook':slug,'expiry':int(time.time())+lease,'freeze':freeze_ref,'track':track,'id':batch,'bytes':sum(x['bytes'] for x in refs)}
(out/'public.json').write_text(json.dumps(rec))
print(batch,track,len(refs),rec['bytes'],freeze_ref['sha256'])
