from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median,quantiles
import json,sys
from botocore.config import Config
from botocore.session import Session

root=Path(__file__).parent
s=Session(profile='r2-ocamo').create_client('s3',region_name='auto',endpoint_url='https://<R2_ACCOUNT_ID>.r2.cloudflarestorage.com',config=Config(signature_version='s3v4',s3={'addressing_style':'path'}))
b='ocamo-research'
freeze=json.loads((root/'run/freeze-ref.json').read_bytes())['sha256']
def get(key):
    with s.get_object(Bucket=b,Key=key)['Body'] as f:
        return json.load(f)
def listing(prefix):
    return [item for page in s.get_paginator('list_objects_v2').paginate(Bucket=b,Prefix=prefix) for item in page.get('Contents',[])]
def stats(values):
    if not values:return None
    return {'n':len(values),'p50':round(median(values),3),'p95':round(quantiles(values,n=100,method='inclusive')[94],3) if len(values)>1 else None}
def stats_field(recs,key):
    return stats([r[key] for r in recs if type(r.get(key)) in (int,float)])
def measure(module):
    base=f'projects/ocamo/phase-iv/formal/{freeze}/module-{module}/'
    objects=listing(base)
    accepted=[r['Key'] for r in objects if r['Key'].endswith(f'/FORMAL_MODULE_{module.upper()}_READBACK.json')]
    with ThreadPoolExecutor(6) as pool:
        readbacks=list(pool.map(get,sorted(accepted)))
    worker_keys=[]
    for r in readbacks:
        assert r['status']=='INDEPENDENT_READBACK_COMPLETE' and r['freeze_sha256']==freeze
        first=next(iter(r['artifacts'].values()))['key']
        path=first.split('/track-',1)[1].split('/')
        start='/'.join(path[:2]) if path[1].startswith('attempt-') else path[0]
        worker_keys.append(base+'track-'+start+'/FORMAL_BATCH_RECEIPT.json')
    with ThreadPoolExecutor(6) as pool:
        receipts=list(pool.map(get,worker_keys))
    coverage={'objects_verified':sum(len(r['artifacts']) for r in readbacks),'verified_bytes':sum(a['bytes'] for r in readbacks for a in r['artifacts'].values())}
    if module=='iii':
        checks=[a.get('checks',{}) for r in readbacks for a in r['artifacts'].values()]
        coverage.update(witness_arrays=sum(c.get('computed_witnesses',0) for c in checks),extension_evaluations=sum(c.get('extension_evaluations',0) for c in checks),descriptor_queries=sum(c.get('query_count',0) for c in checks))
    accepted_ids=[r.get('track',r.get('trajectory')) for r in readbacks]
    outputs={}
    for obj in objects:
        rel=obj['Key'][len(base):].split('/')
        if rel[0].startswith('track-'):
            idx=int(rel[0].removeprefix('track-'))
            if idx not in accepted_ids:
                outputs[idx]=outputs.get(idx,0)+1
    return {'accepted':accepted_ids,'partial_object_counts':outputs,'objects':len(objects),
        'storage_bytes':sum(o['Size'] for o in objects),'storage_classes':sorted(set(o.get('StorageClass') for o in objects)),
        'coverage':coverage,'science_seconds':stats_field(receipts,'science_seconds'),'restore_seconds':stats_field(receipts,'restore_seconds'),
        'restored_bytes':stats_field(receipts,'restored_bytes'),'artifact_upload_seconds':stats_field(receipts,'artifact_upload_seconds'),
        'worker_seconds':stats_field(receipts,'worker_seconds'),'peak_rss_bytes':stats_field(receipts,'peak_process_rss_bytes')}

with ThreadPoolExecutor(3) as pool:
    results=dict(zip(('i','ii','iii'),pool.map(measure,('i','ii','iii'))))
print(json.dumps(results,sort_keys=True,indent=2))
