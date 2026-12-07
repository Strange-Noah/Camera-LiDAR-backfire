from pathlib import Path
import hashlib,json,sys,subprocess,time
from botocore.config import Config
from botocore.exceptions import ClientError
from botocore.session import Session

folder=Path(sys.argv[1])
root=Path(__file__).parent
group=json.loads((folder/'public.json').read_bytes())
module=group['module'].lower().removeprefix('module_')
assert module in ('ii','iii')
s=Session(profile='r2-ocamo').create_client('s3',region_name='auto',endpoint_url='https://<R2_ACCOUNT_ID>.r2.cloudflarestorage.com',config=Config(signature_version='s3v4',s3={'addressing_style':'path'}))
b='ocamo-research'
results=[]
for job in group['tracks']:
    track=job['track'];prefix=job['prefix']
    record=folder/'individual'/str(track)
    start=time.monotonic()
    try:
        s.head_object(Bucket=b,Key=prefix+'/FORMAL_BATCH_RECEIPT.json')
    except ClientError as e:
        if e.response['Error']['Code'] not in ('404','NoSuchKey','NotFound'):
            raise
        results.append({'track':track,'status':'NO_TERMINAL_RECEIPT'})
        continue
    local=record/'verified.json'
    r=json.loads(local.read_bytes()) if local.exists() else {}
    if r.get('status')=='INDEPENDENT_READBACK_COMPLETE':
        key=job.get('canonical_prefix',prefix)+f'/FORMAL_MODULE_{module.upper()}_READBACK.json'
        with s.get_object(Bucket=b,Key=key)['Body'] as body:
            assert body.read()==local.read_bytes()
    else:
        subprocess.run([sys.executable,str(root/f'collect_formal_{module}.py'),str(record)],check=True)
        r=json.loads(local.read_bytes())
    assert r['track']==track and r['freeze_sha256']==group['freeze']['sha256']
    results.append({'track':track,'status':r['status'],'sha256':hashlib.sha256(local.read_bytes()).hexdigest(),
                    'science_seconds':r.get('science_seconds'),'remaining':r['remaining'],
                    'readback_wall_seconds':round(time.monotonic()-start,3)})
(folder/'readback.json').write_text(json.dumps(results,sort_keys=True,indent=2)+'\n')
print(json.dumps(results))
