"""Independently validate each completed trajectory in an official Kaggle CPU batch."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,json,sys,time
from urllib3.exceptions import ProtocolError
from botocore.config import Config
from botocore.exceptions import ClientError, IncompleteReadError, ResponseStreamingError, ReadTimeoutError
from botocore.session import Session
folder=Path(sys.argv[1])
queue=json.loads((folder/'public.json').read_bytes())
client=Session(profile='r2-ocamo').create_client('s3',region_name='auto',endpoint_url='https://<R2_ACCOUNT_ID>.r2.cloudflarestorage.com',config=Config(signature_version='s3v4',s3={'addressing_style':'path'},connect_timeout=10,read_timeout=25,retries={'total_max_attempts':3}))
bucket='ocamo-research'

def get(key):
    with client.get_object(Bucket=bucket,Key=key)['Body'] as response:
        return response.read()

def sha(buf):
    return hashlib.sha256(buf).hexdigest()

def put_checked(key, raw):
    try:
        client.put_object(Bucket=bucket,Key=key,Body=raw,IfNoneMatch='*')
    except ClientError as error:
        if error.response['Error'].get('Code') not in ('412','PreconditionFailed'): raise
    assert get(key)==raw

def encode(value):
    return (json.dumps(value,indent=2,sort_keys=True)+'\n').encode()

def verify(q):
    started=time.monotonic()
    prefix=q['prefix']; ordinal=q['track']
    try:
        receipt_raw=get(prefix+'/FORMAL_BATCH_RECEIPT.json')
    except ClientError as error:
        if error.response['Error'].get('Code') in ('404','NoSuchKey','NotFound'):
            return {'track':ordinal,'status':'NO_TERMINAL_RECEIPT'}
        raise
    r=json.loads(receipt_raw)
    assert r['track']==ordinal and r['freeze_sha256']==queue['freeze']['sha256']
    if r['status']!='MODULE_I_TRACK_UPLOAD_COMPLETE':
        return {'track':ordinal,'status':r['status'],'exception':r.get('exception_type')}
    expected={f'final/{ordinal:03}.json',*(f'online-state/{ordinal:03}-{f:02}.npz' for f in range(40)),
              *(f'fixed-matrices/{ordinal:03}-{f:02}.{ext}' for f in (0,9,19,29,39) for ext in ('json','npz'))}
    assert set(r['artifacts'])==expected
    def check_item(item):
        name,expected=item; key=prefix+'/'+name
        for attempt in range(3):
            h=hashlib.sha256()
            n=0
            try:
                with client.get_object(Bucket=bucket,Key=key)['Body'] as source:
                    while chunk:=source.read(2**20):
                        h.update(chunk)
                        n+=len(chunk)
                break
            except (ProtocolError, IncompleteReadError, ResponseStreamingError, ReadTimeoutError):
                if attempt==2:
                    raise
                time.sleep(1+attempt)
        assert n==expected['bytes'] and h.hexdigest()==expected['sha256'],name
        return name,dict(expected,key=key)
    with ThreadPoolExecutor(2) as pool: verified=dict(pool.map(check_item,r['artifacts'].items()))
    final=json.loads(get(verified[f'final/{ordinal:03}.json']['key']))
    probes=final['probes']
    assert final['track']==ordinal and final['freeze']==r['freeze_sha256']
    assert [x['frame'] for x in probes]==list(range(40))
    assert [x['frame'] for x in probes if 'bank' in x]==[0,9,19,29,39]
    assert set(final['online'])=={'Original OCaMo','Uniform','Numerical Oracle','Conditional v1','N2','N3'}
    assert all(len(t)==40 and sum(f['logical_frame_requests'] for f in t)==280 for t in final['online'].values())
    for frame in probes:
        for kind in ('bank','online_state'):
            if kind in frame:
                ref=frame[kind]['matrix'] if kind=='bank' else frame[kind]
                assert verified[ref['path']]['sha256']==ref['sha256']
    evidence={'status':'INDEPENDENT_READBACK_COMPLETE','scope':'Module I one formal Historical Test trajectory',
              'freeze_sha256':r['freeze_sha256'],'trajectory':ordinal,'frames':40,'full_banks':5,
              'matched_online_comparators':6,'artifacts':verified,'source_receipt_sha256':sha(receipt_raw),
              'science_seconds':r['science_seconds'],'restore_seconds':r['restore_seconds']}
    key=q.get('canonical_prefix',prefix)+'/FORMAL_MODULE_I_READBACK.json'
    raw=encode(evidence);put_checked(key,raw)
    return {'track':ordinal,'status':evidence['status'],'key':key,'sha256':sha(raw),
            'science_seconds':r['science_seconds'],'restore_seconds':r['restore_seconds'],
            'independent_readback_wall_seconds':time.monotonic()-started}

previous_file=folder/'readback.json'
previous={row['track']:row for row in json.loads(previous_file.read_bytes()) if row['status']=='INDEPENDENT_READBACK_COMPLETE'} if previous_file.is_file() else {}
def prior_or_verify(q):
    if q['track'] not in previous:return verify(q)
    row=previous[q['track']]
    assert row['key']==q.get('canonical_prefix',q['prefix'])+'/FORMAL_MODULE_I_READBACK.json'
    assert sha(get(row['key']))==row['sha256']
    return row
out=[prior_or_verify(q) for q in queue['tracks']]
(folder/'readback.json').write_bytes(encode(out))
for row in out:print(row,flush=True)
