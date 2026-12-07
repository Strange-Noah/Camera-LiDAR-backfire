from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import sys
import tarfile

from botocore.config import Config
from botocore.session import Session

folder = Path(sys.argv[1])
batch = json.loads((folder / 'public.json').read_bytes())
assert batch['module'] == 'MODULE_III'
job = batch['tracks'][0]
bucket = 'ocamo-research'
client = Session(profile='r2-ocamo').create_client(
    's3', region_name='auto',
    endpoint_url='https://<R2_ACCOUNT_ID>.r2.cloudflarestorage.com',
    config=Config(signature_version='s3v4', s3={'addressing_style':'path'}),
)
prefix = job['prefix'] + '/'
expected = {task + '.tar' for task in job['tasks']}
matches = sorted(
    obj['Key'] for obj in client.list_objects_v2(Bucket=bucket, Prefix=prefix).get('Contents', [])
    if obj['Key'].removeprefix(prefix) in expected
)
if not matches:
    sys.exit(10)
first = matches[0]
with client.get_object(Bucket=bucket, Key=first)['Body'] as stream:
    contents = stream.read()
with tarfile.open(fileobj=BytesIO(contents), mode='r:') as archive:
    with archive.extractfile('result.json') as stream:
        result = json.load(stream)
assert result['split'] == 'historical_test' and result['trajectory'] == job['track']
task = first.removeprefix(prefix).removesuffix('.tar')
if task.startswith('III-ceiling-'):
    assert result['frame'] == int(task.split('-')[-1]) and len(result['configurations']) == 16
elif task.startswith('extension-'):
    assert result['frame'] == int(task.split('-')[-1]) and len(result['records']) == 48
else:
    assert task == 'III-response-test' and len(result['full_frame_summary']) == 40
record = {'track':job['track'], 'science_objects':len(matches), 'startup_science_readback':{
    'key':first, 'sha256':sha256(contents).hexdigest(), 'bytes':len(contents),
}}
(folder / 'startup-readback.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record))
