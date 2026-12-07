from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import hashlib,json,sys,tarfile
import numpy as np
from botocore.config import Config
from botocore.session import Session
from botocore.exceptions import ClientError

d=Path(__file__).parent
w=Path(sys.argv[1]) if len(sys.argv)>1 else d/'formal-iii'; q=json.loads((w/'public.json').read_bytes())
prefix=q['prefix']; track=q['track']
client=Session(profile='r2-ocamo').create_client('s3',region_name='auto',endpoint_url='https://<R2_ACCOUNT_ID>.r2.cloudflarestorage.com',config=Config(signature_version='s3v4',s3={'addressing_style':'path'}))
bucket='ocamo-research'
def get(key):
    with client.get_object(Bucket=bucket,Key=key)['Body'] as stream:return stream.read()
def sha(value): return hashlib.sha256(value).hexdigest()
raw=get(prefix+'/FORMAL_BATCH_RECEIPT.json')
receipt=json.loads(raw)
assert receipt['freeze_sha256']==q['freeze']['sha256'] and receipt['track']==track and receipt['module_i_verified_sha256']==q['module_i_sha256']

if 'module_ii_sha256' in q:
    assert receipt.get('module_ii_verified_sha256')==q['module_ii_sha256']

def verify(item):
    task,ref=item
    key=prefix+'/'+task+'.tar'
    data=get(key)
    assert len(data)==ref['bytes'] and sha(data)==ref['sha256']
    with tarfile.open(fileobj=BytesIO(data),mode='r:') as archive:
        r=json.load(archive.extractfile('result.json'))
        assert r['split']=='historical_test' and r['trajectory']==track
        details={}
        if task.startswith('III-ceiling-'):
            assert r['frame']==int(task.split('-')[-1]) and len(r['configurations'])==16
            computed=set()
            with np.load(BytesIO(archive.extractfile('witnesses.npz').read()),allow_pickle=False) as witnesses:
                ids=witnesses['feature_ids']
                for name, config in r['configurations'].items():
                    if 'equivalent_constraints_to' in config:
                        assert config['equivalent_constraints_to'] in r['configurations']
                        continue
                    assert config['local_lp']['lower']<=config['local_lp']['upper']+1e-6
                    assert config['response_qp']['gap']>=-1e-8
                    assert set(config['geometry'])=={'0.5','1.0','2.0'}
                    for result in config['geometry'].values():
                        assert result['lower']<=result['upper']+1e-6 and result['status'] in {'FEASIBLE','RULED_OUT','UNRESOLVED'}
                        wgt=witnesses[result['weight_array']]
                        assert wgt.shape==ids.shape and np.isfinite(wgt).all() and wgt.min()>=-1e-6 and wgt.max()<=4+1e-6
                        assert np.isclose(wgt.sum(),len(ids),rtol=2e-7,atol=1e-7)
                        computed.add(result['weight_array'])
                details['computed_witnesses']=len(computed)
        elif task.startswith('extension-'):
            assert r['frame']==int(task.split('-')[-1]) and len(r['records'])==48 and r['coarse_additions']<=64
            assert all(len(rec['iterations'])==3 and all(it['legal_candidates']<=26 for it in rec['iterations']) for rec in r['records'])
            assert all('held_out_hard_min' in rec for rec in r['records'])
            with np.load(BytesIO(archive.extractfile('extension.npz').read()),allow_pickle=False) as ext:
                n=r['physical_new_evaluations']
                assert 0<n<=64+78*48 and ext['candidates_rad'].shape==(n,3)
                assert np.max(np.abs(ext['candidates_rad']))<=np.deg2rad(18)+1e-14
                assert ext['feature_losses'].shape==(n,len(ext['feature_ids']))
            details['extension_evaluations']=n
        elif task=='III-response-test':
            assert len(r['full_frame_summary'])==40 and r['train_rows']==17920
            assert set(r['per_track_stratified_neighbors'])=={'X0','Xphysics','Xnew'}
            with np.load(BytesIO(archive.extractfile('predictions.npz').read()),allow_pickle=False) as predictions:
                assert len(predictions['query_ids'] if 'query_ids' in predictions else predictions['feature_identity'])==r['population']
            details['query_count']=r['population']
        else:raise ValueError('Unexpected task identity')
    return task,dict(ref,key=key,checks=details)

with ThreadPoolExecutor(3) as pool:
    artifacts=dict(pool.map(verify,receipt['artifacts'].items()))
complete=receipt['status']=='MODULE_III_TRACK_UPLOAD_COMPLETE' and set(artifacts)==set(q['tasks'])
report={'status':'INDEPENDENT_READBACK_COMPLETE' if complete else 'PARTIAL_INDEPENDENT_READBACK',
        'track':track,'freeze_sha256':receipt['freeze_sha256'],'worker_receipt_sha256':sha(raw),
        'artifacts':artifacts,'remaining':sorted(set(q['tasks'])-set(artifacts)),
        'science_seconds':receipt.get('science_seconds')}
key=prefix+('/FORMAL_MODULE_III_READBACK.json' if complete else '/PARTIAL_MODULE_III_READBACK.json')
body=(json.dumps(report,sort_keys=True,indent=2)+'\n').encode()
try:client.put_object(Bucket=bucket,Key=key,Body=body,IfNoneMatch='*')
except ClientError as e:
    if e.response['Error'].get('Code') not in ('412','PreconditionFailed'):raise
assert get(key)==body
(w/'verified.json').write_bytes(body)
print(key,sha(body),len(artifacts),receipt['status'])
