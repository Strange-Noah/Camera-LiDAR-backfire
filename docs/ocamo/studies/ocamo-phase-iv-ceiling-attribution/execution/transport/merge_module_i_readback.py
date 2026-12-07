"""Import independently generated R2 evidence without re-reading large matrices."""
import hashlib,json,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from botocore.config import Config
from botocore.exceptions import ClientError, IncompleteReadError, ReadTimeoutError, ResponseStreamingError
from botocore.session import Session
from urllib3.exceptions import ProtocolError

folder=Path(sys.argv[1])
batch=json.loads((folder/'public.json').read_bytes())
cli=Session(profile='r2-ocamo').create_client('s3',region_name='auto',endpoint_url='https://<R2_ACCOUNT_ID>.r2.cloudflarestorage.com',config=Config(signature_version='s3v4',s3={'addressing_style':'path'},connect_timeout=8,read_timeout=15,retries={'total_max_attempts':2}))
bucket='ocamo-research'
def read(key):
    for attempt in range(3):
        try:
            with cli.get_object(Bucket=bucket,Key=key)['Body'] as body:return body.read()
        except (ProtocolError,IncompleteReadError,ResponseStreamingError,ReadTimeoutError):
            if attempt==2:raise
            time.sleep(1+attempt)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def verify(task):
    i=task['track']
    prefix=task['prefix']+'/'
    canonical=task.get('canonical_prefix',task['prefix'])+'/'
    key=canonical+'FORMAL_MODULE_I_READBACK.json'
    try:raw=read(key)
    except ClientError as e:
        if e.response['Error']['Code'] not in ('404','NoSuchKey','NotFound'):raise
        return {'track':i,'status':'NO_INDEPENDENT_READBACK'}
    result=json.loads(raw)
    if i==106 and result['artifacts']['final/106.json']['key']==canonical+'attempt-02/final/106.json':
        prefix=canonical+'attempt-02/'
    terminal=read(prefix+'FORMAL_BATCH_RECEIPT.json')
    receipt=json.loads(terminal)
    frozen=batch['freeze']['sha256']
    assert result['status']=='INDEPENDENT_READBACK_COMPLETE' and receipt['status']=='MODULE_I_TRACK_UPLOAD_COMPLETE'
    assert result['source_receipt_sha256']==sha(terminal)
    assert result['trajectory']==receipt['track']==i and result['freeze_sha256']==receipt['freeze_sha256']==frozen
    assert result['frames']==40 and result['full_banks']==5 and result['matched_online_comparators']==6
    expected={f'final/{i:03}.json',*(f'online-state/{i:03}-{f:02}.npz' for f in range(40)),
        *(f'fixed-matrices/{i:03}-{f:02}.{ext}' for f in (0,9,19,29,39) for ext in ('json','npz'))}
    assert set(result['artifacts'])==set(receipt['artifacts'])==expected
    for name,ref in receipt['artifacts'].items():assert result['artifacts'][name]==dict(ref,key=prefix+name)
    return dict(track=i,status=result['status'],key=key,sha256=sha(raw),science_seconds=result['science_seconds'],restore_seconds=result['restore_seconds'])
with ThreadPoolExecutor(3) as pool:rows=list(pool.map(verify,batch['tracks']))
tmp=folder/'readback-merge.json.tmp'
tmp.write_text(json.dumps(rows))
tmp.replace(folder/'readback.json')
print([(r['track'],r['status']) for r in rows])
