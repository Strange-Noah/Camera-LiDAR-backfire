"""Read final Phase IV CPU state, scientific object inventory and billing evidence."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from statistics import median, quantiles
import json
import re
import subprocess
import sys

import module_ii_final_reduce as r

base = Path(__file__).parent
root = f'projects/ocamo/phase-iv/formal/{r.freeze_hash}'
terminal = {'COMPLETE','ERROR','CANCELLED','FAILED'}
phase_kernel = 'mathewzhou/ocamo-phase-iv'
grant_name = re.compile(r'mathewzhou/ocamo-(?:iv|phase-iv)-.*-grant$')

def kaggle(*parts):
    return subprocess.check_output(['kaggle','-W',*parts],text=True,timeout=35)

def list_all(resource, search):
    output = kaggle(resource,'list','--mine','-s',search,'--page-size','200','--format','json')
    lines = [line for line in output.splitlines() if not line.startswith('Warning:')]
    clean = '\n'.join(lines).strip()
    if clean.startswith('No ') and 'found' in clean.lower():
        return []
    rows = json.loads(clean)
    assert isinstance(rows,list) and len(rows)<200
    return rows

def provider_readback():
    kernels = sorted({row['ref'] for row in list_all('kernels','OCaMo Phase IV')
                      if row['ref'].startswith(phase_kernel)})
    known = {'mathewzhou/ocamo-phase-iv-formal-module-iii'+suffix
             for suffix in ('','-lane-2','-lane-3','-lane-4')}
    assert known <= set(kernels)
    def read(name):
        output = kaggle('kernels','status',name)
        matches = re.findall(r'KernelWorkerStatus\.([A-Z_]+)',output)
        assert len(matches)==1
        return name,matches[0]
    with ThreadPoolExecutor(4) as pool:
        statuses = dict(pool.map(read,kernels))
    grants = set()
    for query in ('ocamo-iv','ocamo-phase-iv'):
        grants.update(row['ref'] for row in list_all('datasets',query) if grant_name.fullmatch(row['ref']))
    return {'states':statuses,'all_session_slots_released':all(s in terminal for s in statuses.values()),
            'listed_temporary_datasets':sorted(grants),'query':'Official Kaggle CLI authenticated listing and per-notebook status'}

def resource_readback(manifest):
    assert all(row['count']==108 for row in manifest['modules'].values())
    items = [entry for page in r.client.get_paginator('list_objects_v2').paginate(
        Bucket=r.bucket,Prefix=root+'/') for entry in page.get('Contents',[])]
    classes = {}
    for entry in items:
        storage_class = entry.get('StorageClass','UNREPORTED')
        classes[storage_class] = classes.get(storage_class,0)+entry['Size']
    def distribution(values):
        return {'n':len(values),'total':sum(values),'p50':median(values),
                'p95':quantiles(values,n=100,method='inclusive')[94]} if len(values)>1 else None
    def worker(job):
        module,track,ref=job
        receipt=r.read(ref)
        assert receipt['status']=='INDEPENDENT_READBACK_COMPLETE' and receipt['freeze_sha256']==r.freeze_hash
        artifact=next(iter(receipt['artifacts'].values()))['key']
        canonical=f'{root}/module-{module.lower()}/track-{track:03}/'
        assert artifact.startswith(canonical)
        head=artifact.removeprefix(canonical).split('/',1)[0]
        prefix=canonical+(head+'/' if head.startswith('attempt-') else '')
        sha=next(receipt[k] for k in ('worker_receipt_sha256','source_receipt_sha256','results_sha256') if k in receipt)
        meta=r.read({'key':prefix+'FORMAL_BATCH_RECEIPT.json','sha256':sha})
        assert meta['track']==track and meta['freeze_sha256']==r.freeze_hash
        return module,track,meta
    tasks=[(mod,int(track),ref) for mod,section in manifest['modules'].items() for track,ref in section['verified'].items()]
    grouped={m:[] for m in manifest['modules']}
    with ThreadPoolExecutor(8) as pool:
        for module,track,meta in pool.map(worker,tasks):
            grouped[module].append(meta)
    modules={}
    fields=('science_seconds','worker_seconds','restore_seconds','restored_bytes',
            'artifact_upload_seconds','peak_process_rss_bytes')
    for name, records in grouped.items():
        shards=[x for x in items if x['Key'].startswith(root+'/module-'+name.lower()+'/')]
        modules[name]={'independent_tracks':len(records),'objects_in_module_prefix':len(shards),
                       'stored_bytes':sum(x['Size'] for x in shards),
                       'measurements':{field:distribution([row[field] for row in records
                           if type(row.get(field)) in (int,float)]) for field in fields}}
    estimate=ceil(classes.get('STANDARD',0)/10**9)*.015
    return {'formal_prefix':root,'objects':len(items),'stored_bytes_by_class':classes,
            'modules':modules,'reported_science_times_are_worker_wall_time':True,
            'standard_storage_30_day_gross_list_price_usd':round(estimate,3),
            'scope':'Current immutable formal subtree. Includes retained retries. Excludes validation, other projects and next archive objects.',
            'pricing_source':'https://developers.cloudflare.com/r2/pricing/',
            'account_invoice_status':'NOT_AVAILABLE_TO_S3_CONTROL',
            'observed_r2_class_a_class_b_charges_usd':None,
            'free_cpu_compute_usd':0}

def write_receipt(name, report):
    body=(json.dumps(report,sort_keys=True,indent=2)+'\n').encode()
    digest=r.sha256(body).hexdigest()
    key=f'{root}/closure-v1/{name}_{digest[:12]}.json'
    r.client.put_object(Bucket=r.bucket,Key=key,Body=body,IfNoneMatch='*')
    ref={'key':key,'sha256':digest,'bytes':len(body)}
    assert r.read(ref)==report
    (base/(name.lower()+'-ref.json')).write_text(json.dumps(ref)+'\n')
    print(json.dumps(ref))

if __name__=='__main__':
    if sys.argv[1:] == ['--provider-only']:
        print(json.dumps(provider_readback(),sort_keys=True))
    else:
        manifest=json.loads(Path(sys.argv[1]).read_bytes())
        assert not manifest['active_provider_batches_and_auth_cleanup_scope']
        assert all(row['count']==108 for row in manifest['modules'].values())
        provider=provider_readback()
        assert provider['all_session_slots_released'] and not provider['listed_temporary_datasets']
        report={'status':'RESOURCE_RELEASE_READBACK_COMPLETE',
                'observed_at':datetime.now(timezone.utc).isoformat(),
                'freeze_sha256':r.freeze_hash,'provider':provider,'storage_and_billing':resource_readback(manifest)}
        write_receipt('FINAL_BILLING_READBACK',report)
