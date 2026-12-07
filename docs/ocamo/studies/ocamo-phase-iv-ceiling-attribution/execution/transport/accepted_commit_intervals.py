"""Measure elapsed time between successive object commits in serial workers."""
from collections import defaultdict
from pathlib import Path
import json,statistics
from botocore.config import Config
from botocore.session import Session

root=Path(__file__).parent
client=Session(profile='r2-ocamo').create_client('s3',region_name='auto',endpoint_url='https://<R2_ACCOUNT_ID>.r2.cloudflarestorage.com',config=Config(signature_version='s3v4',s3={'addressing_style':'path'}))
bucket='ocamo-research'
def group(path):
    if path.startswith(('II-00-','II-02-','II-05-')):
        return path.split('-')[2]
    if path.startswith('II-matched-'):
        return 'fixed_weight_matched'
    if path.startswith('II-cumulative-'):
        return 'cumulative'
    if path.startswith('III-ceiling-'):
        return 'ceiling'
    if path.startswith('III-response-'):
        return 'response'
    if path.startswith('extension-'):
        return 'extension'
    raise ValueError(path)

output={}
for module in ('ii','iii'):
    receipt=json.loads((root/f'formal-{module}/verified.json').read_bytes())
    artifacts=receipt['artifacts']
    assert receipt['status']=='INDEPENDENT_READBACK_COMPLETE'
    prefix=next(iter(artifacts.values()))['key'].rsplit('/',1)[0]+'/'
    objects=client.list_objects_v2(Bucket=bucket,Prefix=prefix)['Contents']
    leaf={a['key']:name for name,a in artifacts.items()}
    sequence=sorted((o['LastModified'],leaf[o['Key']]) for o in objects if o['Key'] in leaf)
    assert len(sequence)==len(artifacts)
    samples=defaultdict(list)
    for (previous,_),(current,name) in zip(sequence,sequence[1:]):
        samples[group(name)].append((current-previous).total_seconds())
    output[module]={key:{'n':len(times),'median':statistics.median(times),
                  'p95':statistics.quantiles(times,n=100,method='inclusive')[94] if len(times)>1 else None}
                 for key,times in sorted(samples.items())}
print(json.dumps(output,sort_keys=True))
