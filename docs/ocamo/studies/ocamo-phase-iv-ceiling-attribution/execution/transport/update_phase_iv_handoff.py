from datetime import datetime,timezone
from pathlib import Path
from statistics import median
import hashlib,json,sys,time
from urllib3.exceptions import ProtocolError
from botocore.config import Config
from botocore.session import Session
from botocore.exceptions import ClientError, IncompleteReadError, ResponseStreamingError, ReadTimeoutError

d=Path(__file__).parent
def read(p):return json.loads(p.read_bytes())
def sha(x):return hashlib.sha256(x).hexdigest()
client=Session(profile='r2-ocamo').create_client('s3',region_name='auto',endpoint_url='https://<R2_ACCOUNT_ID>.r2.cloudflarestorage.com',config=Config(signature_version='s3v4',s3={'addressing_style':'path'}))
bucket='ocamo-research'
def get(key):
    for attempt in range(3):
        try:
            with client.get_object(Bucket=bucket,Key=key)['Body'] as r:
                return r.read()
        except (ProtocolError, IncompleteReadError, ResponseStreamingError, ReadTimeoutError):
            if attempt==2:raise
            time.sleep(1+attempt)
def listing(prefix):
    for result in client.get_paginator('list_objects_v2').paginate(Bucket=bucket,Prefix=prefix+'/'):
        yield from (e['Key'] for e in result.get('Contents',[]))
def plain_batch(folder):
    q=read(folder/'public.json')
    return {k:q[k] for k in ('id','notebook','dataset','prefix','track','expiry','module','transport_sha256') if k in q}

freeze=read(d/'run/freeze-ref.json')
raw=get(freeze['key'])
assert len(raw)==freeze['bytes'] and sha(raw)==freeze['sha256']
f=json.loads(raw)
assert f['status']=='FROZEN' and f['historical_test_authorized'] and f['population']['tracks']==108
root='projects/ocamo/phase-iv/formal/'+freeze['sha256']
assembly={}
last=d/'active-handoff.json'
previous=read(last) if last.is_file() else {}
cached={}
if previous.get('pretest_freeze')==freeze and previous.get('modules'):
    raw=last.read_bytes()
    oldkey=freeze['key'].rsplit('/',1)[0]+'/FORMAL_CONTINUATION_'+sha(raw)[:12]+'.json'
    assert get(oldkey)==raw
    cached={v['key']:(int(k),v) for m in previous['modules'].values() for k,v in m['verified'].items()}
for module in ('I','II','III'):
    suffix=f'/FORMAL_MODULE_{module}_READBACK.json'
    completed={}
    for key in listing(root+'/module-'+module.lower()):
        if not key.endswith(suffix):continue
        if key in cached:
            track,receipt=cached[key]
            completed[track]=receipt
            continue
        raw=get(key);r=json.loads(raw)
        if r['status']!='INDEPENDENT_READBACK_COMPLETE':continue
        assert r['freeze_sha256']==freeze['sha256']
        track=r.get('track',r.get('trajectory'))
        assert type(track) is int and 0<=track<108 and track not in completed
        completed[track]={'key':key,'sha256':sha(raw),'science_seconds':r.get('science_seconds')}
    assembly[module]={'verified':completed,'count':len(completed),'remaining':[x for x in range(108) if x not in completed]}
assert set(assembly['III']['verified'])<=set(assembly['II']['verified'])<=set(assembly['I']['verified'])
active=[]
for param in sys.argv[1:]:
    folder=Path(param)
    q=read(folder/'public.json')
    row=plain_batch(folder)
    if 'tracks' in q:
        row['trajectory_outputs']={t['track']:t['prefix'] for t in q['tracks']}
    if 'module' not in row and 'tracks' in q:
        row['module']='MODULE_I'
    row['provider_status']='RUNNING'
    row['public_batch_control']=q
    active.append(row)
seconds=[x['science_seconds'] for x in assembly['I']['verified'].values() if x['science_seconds'] is not None]
out={'status':'RUNNING','phase':'IV','at_utc':datetime.now(timezone.utc).isoformat(),'pretest_freeze':freeze,
     'population':f['population'],'module_i_median_science_seconds_observed':median(seconds),
     'modules':assembly,'active_provider_batches_and_auth_cleanup_scope':active,
     'provider_independent_sequential_launch':'UNVERIFIED','new_paid_compute_usd':0,
     'continuation_tools':{'key':freeze['key'].rsplit('/',1)[0]+'/FORMAL_CONTINUATION_TOOLS_V2.tar.gz',
                           'sha256':sha((d/'verified-formal-tools.tar.gz').read_bytes())}}
extras=d/'verified-FORMAL_MODULE_III_TOOLS.tar.gz'
if extras.is_file():
    extra_key=freeze['key'].rsplit('/',1)[0]+'/FORMAL_MODULE_III_TOOLS.tar.gz'
    extra_sha=sha(extras.read_bytes())
    assert sha(get(extra_key))==extra_sha
    out['module_iii_tools']={'key':extra_key,'sha256':extra_sha}
out['released_batches']=[
    {'module':'I','tracks':list(range(1,7)),'provider':'COMPLETE','temporary_dataset_deleted':True},
    {'module':'II','tracks':[0],'provider':'COMPLETE','temporary_dataset_deleted':True},
    {'module':'III','tracks':[0],'provider':'COMPLETE','temporary_dataset_deleted':True}]
out['released_batches'].extend(read(p) for p in sorted(d.glob('formal-*-groups/group-*/released.json')))
out['released_batches'].extend(read(p) for p in sorted(d.glob('formal-groups/group-*/released.json')))
inflight={m:set() for m in ('I','II','III')}
for worker in active:
    inflight[worker['module'].removeprefix('MODULE_')].update(worker.get('trajectory_outputs',{}))
for m,prev in (('I',None),('II','I'),('III','II')):
    accepted=set(assembly[m]['verified'])
    assembly[m]['submitted_pending_acceptance']=sorted(inflight[m]-accepted)
    assembly[m]['not_submitted']=sorted(set(range(108))-accepted-inflight[m])
    eligible=set(range(108)) if prev is None else set(assembly[prev]['verified'])
    assembly[m]['ready_unsubmitted']=sorted(eligible-accepted-inflight[m])
more=d/'phase-iv-tools-v3-ref.json'
if more.is_file():
    ref=read(more)
    contents=get(ref['key'])
    assert (len(contents),sha(contents))==(ref['bytes'],ref['sha256'])
    out['batch_tools_v3']=ref
progress=d/'formal-progress.json'
if progress.is_file() and datetime.now(timezone.utc).timestamp()-progress.stat().st_mtime<600:
    out['recent_provider_and_r2_measurements']=read(progress)
startup=d/'lane-3-startup-readback.json'
if startup.is_file():
    row=read(startup)
    assert row.get('startup_science_readback') and row.get('hardware')
    out['module_ii_lane_3_startup_readback']=row
prepared=d/'formal-groups/group-027-038/public.json'
if prepared.is_file():
    row=read(prepared)
    ids=[r['track'] for r in row['tracks']]
    assert ids==list(range(27,39))
    if set(ids)<=set(assembly['I']['ready_unsubmitted']):
        out['next_module_i_unsubmitted_batch']={
            'tracks':ids,'notebook':row['notebook'],'session_limit_seconds':5100,
            'local_grants_expiry':row['expiry'],
            'resume_rule':'Use equivalent local preparation if the grants still cover the entire bounded job, or regenerate them from the manifest and tools. No Kaggle Dataset or Session was created by the preparation.'
        }
new_checks={}
for param in sys.argv[1:]:
    folder=Path(param)
    result=folder/'startup-readback.json'
    if result.is_file():
        row=read(result)
        if row.get('startup_science_readback') and row.get('hardware'):
            new_checks[read(folder/'public.json')['notebook']]=row
if new_checks:
    out['additional_module_ii_startup_readbacks']=new_checks
iii_prepared=d/'formal-iii-groups/group-002-010/public.json'
if iii_prepared.is_file():
    row=read(iii_prepared)
    ids=[r['track'] for r in row['tracks']]
    if set(ids)<=set(assembly['III']['ready_unsubmitted']):
        out['next_module_iii_unsubmitted_batch']={
            'tracks':ids,'notebook':row['notebook'],'session_limit_seconds':13500,
            'local_grants_expiry':row['expiry'],
            'resume_rule':'Use the next available free slot when Module I supply and active search can be maintained. Regenerate grants if they cannot cover the full bounded session. This plan has no active Kaggle Dataset or Session.'
        }
pending_path=d/'recovery-pending.json'
if pending_path.is_file():
    pending=[]
    for row in read(pending_path):
        m=row['module']
        unfinished=sorted(set(row['tracks'])-set(assembly[m]['verified']))
        if unfinished:
            pending.append(dict(row,tracks=unfinished))
            assembly[m]['not_submitted']=[i for i in assembly[m]['not_submitted'] if i not in unfinished]
            assembly[m]['ready_unsubmitted']=[i for i in assembly[m]['ready_unsubmitted'] if i not in unfinished]
    if pending:
        out['provider_terminal_pending_acceptance']=pending
readback_active=d/'readback-auxiliary-status.json'
if readback_active.is_file():
    out['auxiliary_provider_readback']=read(readback_active)
i_recovery=d/'module-i-upload-recovery.json'
if i_recovery.is_file():
    out['module_i_upload_recovery']=read(i_recovery)
aggregate=d/'module-i-aggregate-ref.json'
if aggregate.is_file():
    ref=read(aggregate)
    raw=get(ref['key'])
    assert (len(raw),sha(raw))==(ref['bytes'],ref['sha256'])
    out['module_i_aggregate_readback']=ref
ii_reduce=d/'module-ii-aggregate-ref.json'
if ii_reduce.is_file():
    ref=read(ii_reduce)
    raw=get(ref['key'])
    assert (len(raw),sha(raw))==(ref['bytes'],ref['sha256'])
    out['module_ii_aggregate_readback']=ref
prepared_iii=[]
for span in ('083-090','091-098','099-104','105-107'):
    file=d/f'formal-iii-groups/group-{span}/public.json'
    if file.is_file():
        row=read(file)
        ids=[item['track'] for item in row['tracks']]
        if set(ids)<=set(assembly['III']['ready_unsubmitted']):
            prepared_iii.append({'tracks':ids,'notebook':row['notebook'],
                                 'authorization_expiry_unix':row['expiry']})
if prepared_iii:
    out['next_module_iii_prepared_batches']=prepared_iii
iii_reduce=d/'module-iii-aggregate-ref.json'
if iii_reduce.is_file():
    ref=read(iii_reduce)
    raw=get(ref['key'])
    assert (len(raw),sha(raw))==(ref['bytes'],ref['sha256'])
    out['module_iii_aggregate_readback']=ref
new_iii_checks={}
for param in sys.argv[1:]:
    folder=Path(param)
    q=read(folder/'public.json')
    result=folder/'startup-readback.json'
    if q.get('module')=='MODULE_III' and result.is_file():
        row=read(result)
        if row.get('startup_science_readback'):
            new_iii_checks[q['notebook']]=row
if new_iii_checks:
    out['module_iii_startup_readbacks']=new_iii_checks
publication={}
for label,file in (('module_i_report','module-i-report-ref.json'),
                   ('module_ii_report','module-ii-report-ref.json'),
                   ('module_i_ii_figures','phase-iv-figures-i-ii-ref.json')):
    if (d/file).is_file():
        ref=read(d/file)
        raw=get(ref['key'])
        assert (len(raw),sha(raw))==(ref['bytes'],ref['sha256'])
        publication[label]=ref
if publication:
    out['verified_scientific_publications']=publication
out['next_eligible_shards']={
    'I':assembly['I']['ready_unsubmitted'][:12],
    'II':assembly['II']['ready_unsubmitted'][:8],
    'III':assembly['III']['ready_unsubmitted'][:8],
}
out['continuation_actions']={
    'harvest':{'I':'group_collect.py','II':'collect_search_group.py','III':'collect_search_group.py'},
    'capture_replay_control':'Restore each active entry public_batch_control as public.json and each tracks row to individual/<track>/public.json.',
    'after_module_i':'After the current batch exits and all tracks are reconciled, advance to up to 12 pending trajectories while preserving existing acceptance.',
    'after_module_ii':'Ready trajectories accumulate by eligible Module II receipt. Allocate up to three disjoint Module II CPU lanes while search remains the bottleneck; when enough eligible Module III tracks are available and a slot opens, use a grouped Module III batch. Avoid starving Module I or leaving final eligible work unsubmitted.',
    'module_iii_batch':'group_ii_prepare.py iii <eligible ordinal(s)> followed by submit.sh on the resulting private CPU batch. Select a distinct available Notebook with OCAMO_BATCH_LANE=primary,2,3,4.',
    'module_ii_batch':'Use group_ii_prepare.py with OCAMO_BATCH_LANE=primary,2,3, select up to eight disjoint ready tracks, then use submit.sh. The eight-track envelope is a 20,700-second session and 22,800-second object grants, subject to observed runtime and available free quota.',
    'cleanup':'Delete precisely the temporary private authorization dataset only after provider termination and either independent acceptance or an explicit bounded-recovery receipt.',
    'publication':'R2 only under the existing authorization. Historical Test remains frozen.'
}
data=(json.dumps(out,indent=2,sort_keys=True)+'\n').encode()
key=freeze['key'].rsplit('/',1)[0]+'/FORMAL_CONTINUATION_'+sha(data)[:12]+'.json'
client.put_object(Bucket=bucket,Key=key,Body=data,IfNoneMatch='*')
assert get(key)==data
(d/'active-handoff.json').write_bytes(data)
print(key, sha(data), {k:v['count'] for k,v in assembly.items()}, 'I median',median(seconds))
