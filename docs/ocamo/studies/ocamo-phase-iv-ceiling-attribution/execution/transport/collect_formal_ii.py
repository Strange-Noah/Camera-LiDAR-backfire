from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from math import isclose
import hashlib,json,sys,time
from urllib3.exceptions import ProtocolError
from botocore.config import Config
from botocore.session import Session
from botocore.exceptions import ClientError, IncompleteReadError, ResponseStreamingError, ReadTimeoutError
d=Path(__file__).parent
w=Path(sys.argv[1]) if len(sys.argv)>1 else d/'formal-ii'; q=json.loads((w/'public.json').read_bytes())
prefix=q['prefix']
client=Session(profile='r2-ocamo').create_client('s3',region_name='auto',endpoint_url='https://<R2_ACCOUNT_ID>.r2.cloudflarestorage.com',config=Config(signature_version='s3v4',s3={'addressing_style':'path'}))
bucket='ocamo-research'
def get(key):
    for attempt in range(3):
        try:
            with client.get_object(Bucket=bucket,Key=key)['Body'] as stream:
                return stream.read()
        except (ProtocolError, IncompleteReadError, ResponseStreamingError, ReadTimeoutError):
            if attempt==2:
                raise
            time.sleep(1+attempt)
def sha(value): return hashlib.sha256(value).hexdigest()
raw=get(prefix+'/FORMAL_BATCH_RECEIPT.json');receipt=json.loads(raw)
assert receipt['freeze_sha256']==q['freeze']['sha256'] and receipt['track']==q['track'] and receipt['module_i_verified_sha256']==q['module_i_sha256']
def verify(item):
    task,ref=item
    key=prefix+'/'+task+'.json'
    data=get(key)
    assert len(data)==ref['bytes'] and sha(data)==ref['sha256']
    r=json.loads(data)
    if task.startswith(('II-00-','II-02-','II-05-')):
        assert r['split']=='historical_test' and r['trajectory']==q['track']
        _,share,mode,arm=task.split('-')
        assert r['arm']==arm and r['timing']==mode and len(r['trace'])==40
        for i,f in enumerate(r['trace']):
            assert f['observation']==i+1
            gap=.5 if i==0 else f['available_time']-r['trace'][i-1]['available_time']
            slot=.023165933 if share=='00' else gap*int(share)/100
            assert isclose(f['slot_allowance'],slot,rel_tol=1e-7,abs_tol=1e-7)
            if f['fresh_output']:assert f['output_time']<=f['available_time']+slot+1e-6
    elif task.startswith('II-matched-'):
        assert r['frame']==int(task.rsplit('-',1)[-1]) and set(r['optimizers'])=={'Q','T'}
    elif task=='II-cumulative-shared-test':
        assert [row['frame'] for row in r['prefixes']]==[0,4,9,19,39]
    else:raise ValueError('Unexpected frozen task')
    return task,dict(ref,key=key)
with ThreadPoolExecutor(3) as pool:
    artifacts=dict(pool.map(verify,receipt['artifacts'].items()))
complete=receipt['status']=='MODULE_II_TRACK_UPLOAD_COMPLETE' and set(artifacts)==set(q['tasks'])
report={'status':'INDEPENDENT_READBACK_COMPLETE' if complete else 'PARTIAL_INDEPENDENT_READBACK',
        'track':q['track'],'freeze_sha256':receipt['freeze_sha256'],'worker_receipt_sha256':sha(raw),
        'artifacts':artifacts,'remaining':sorted(set(q['tasks'])-set(artifacts)),
        'scope':'formal frozen Module II replay, matched local probes and cumulative objective',
        'science_seconds':receipt.get('science_seconds')}
if 'hardware_readback' in receipt:
    ref=receipt['hardware_readback']
    hardware_key=prefix+'/EXECUTION_ENVIRONMENT.json'
    hardware_raw=get(hardware_key)
    assert (len(hardware_raw),sha(hardware_raw))==(ref['bytes'],ref['sha256'])
    hardware=json.loads(hardware_raw)
    assert hardware['track']==q['track'] and hardware['freeze_sha256']==q['freeze']['sha256']
    assert hardware['module']=='MODULE_II' and hardware['environment']['cpu_model']
    assert hardware['environment']['threads']==dict.fromkeys(('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'),'1')
    report['hardware_readback']=dict(ref,key=hardware_key,cpu_model=hardware['environment']['cpu_model'])
key=q.get('canonical_prefix',prefix)+('/FORMAL_MODULE_II_READBACK.json' if complete else '/PARTIAL_MODULE_II_READBACK.json')
body=(json.dumps(report,sort_keys=True,indent=2)+'\n').encode()
try:client.put_object(Bucket=bucket,Key=key,Body=body,IfNoneMatch='*')
except ClientError as e:
    if e.response['Error'].get('Code') not in ('412','PreconditionFailed'):raise
assert get(key)==body
print(key,sha(body),len(artifacts),receipt['status'])
(w/'verified.json').write_bytes(body)
