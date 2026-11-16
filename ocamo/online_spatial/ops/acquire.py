"""Disarmed-by-default bridge: existing watcher -> owned GPU -> pilot -> full job.

No auto-acquisition is enabled by installing this source. A new explicit formal
GPU grant and completed CPU admission are mandatory. Lifecycle metadata stays
local; the account API key never enters the GPU workload.
"""
import argparse,base64,fcntl,hashlib,json,os,shlex,subprocess,sys,time,uuid,urllib.error
from pathlib import Path
from ocamo.online_spatial.ops.lease_guard import api
from ocamo.online_spatial.ops.production import atomic
from ocamo.online_spatial.ops.inventory import candidates
from ocamo.online_spatial.ops.funding import read_balance,remaining_authorization


def rows(value):
    if isinstance(value,list):return value
    for key in ['pods','data']:
        if isinstance(value.get(key),list):return value[key]
    raise ValueError('Unrecognized account Pod list; reconciliation required')

def validate_grant(grant,now):
    assert grant['enabled'] is True and grant['scope']=='online-spatial-formal-25'
    assert grant['region']=='EU-RO-1' and grant['volume_id']=='p6vb29fmlu'
    assert 0<grant['max_hourly_usd']<=.89 and 0<grant['max_runtime_seconds']<=108000
    assert grant['container_disk_gb']==30 and 0<grant['max_compute_usd']<=27
    assert now<grant['monitoring_deadline_epoch']


def ssh(state,command,payload=None,timeout=30):
    pod=api('GET','pods/'+state['id']);direct=pod.get('ssh',{}).get('direct')
    if not direct:raise RuntimeError('SSH_NOT_READY')
    assert direct['username']=='root'
    args=['ssh','-i',str(Path.home()/'.ssh/id_ed25519'),'-o','BatchMode=yes','-o','ConnectTimeout=10','-o','StrictHostKeyChecking=accept-new','-o','UserKnownHostsFile='+state['known_hosts'],'-p',str(direct['port']),direct['username']+'@'+direct['host'],command]
    return subprocess.run(args,input=payload,capture_output=True,timeout=timeout,check=True).stdout


def pending_guard(attempt,config):
    cfg=json.loads(config.read_text());g=json.loads(Path(cfg['authorization']).read_text());s=json.loads((attempt/'attempt.json').read_text())
    while time.time()<s['started_epoch']+g['max_runtime_seconds']:
        try:
            state=json.loads((attempt/'attempt.json').read_text())
            if state.get('id'):pod=api('GET','pods/'+state['id'])
            else:
                found=[p for p in rows(api('GET','pods')) if p.get('name')==s['name']]
                if not found:
                    if (attempt/'no-allocation-confirmed').exists():return
                    time.sleep(10);continue
                assert len(found)==1;pod=api('GET','pods/'+found[0]['id'])
            assert pod['name']==s['name'] and pod['gpu']
            if pod['cost']>g['max_hourly_usd'] or {'path':'/workspace','volumeId':g['volume_id']} not in pod['mounts']['network'] or (attempt/'STOP').exists():
                api('POST','pods/'+pod['id']+'/action',{'action':'stop'});api('DELETE','pods/'+pod['id'])
                try:api('GET','pods/'+pod['id'])
                except urllib.error.HTTPError as error:
                    if error.code==404:atomic(attempt/'cleanup.json',{'status':'DELETED_GET404','reason':'allocation violates limits or cancelled','pod_id':pod['id']});return
                raise RuntimeError('Rejected allocation deletion not confirmed')
            ledger=json.loads(Path(g['spend_ledger_path']).read_text()) if g.get('spend_ledger_path') and Path(g['spend_ledger_path']).exists() else {'entries':[]}
            remaining=remaining_authorization(g,ledger)
            bound=dict(g,pod_id=pod['id'],actual_hourly_usd=pod['cost'],started_epoch=s['started_epoch'],funding_initial_snapshot=s.get('funding_initial_snapshot'))
            bound['authorization_total_cap_usd']=g['max_compute_usd'];bound['spent_before_usd_upper']=remaining['spent_gpu_compute_usd_upper']
            bound['max_compute_usd']=g['max_compute_usd']-remaining['spent_gpu_compute_usd_upper'];bound['max_runtime_seconds']=remaining['runtime_remaining_seconds']
            maximum_by_cost=remaining['gpu_compute_remaining_usd']/pod['cost']*3600
            bound['deadline_epoch']=s['started_epoch']+min(bound['max_runtime_seconds'],maximum_by_cost)-1
            atomic(attempt/'bound-grant.json',bound);atomic(attempt/'creation-receipt.json',{'id':pod['id'],'name':s['name'],'created_by':'online-spatial-formal-acquisition'})
            state['id']=pod['id'];atomic(attempt/'attempt.json',state)
            os.execv(sys.executable,[sys.executable,'-B','-m','ocamo.online_spatial.ops.lease_guard','--authorization',str(attempt/'bound-grant.json'),'--creation-receipt',str(attempt/'creation-receipt.json'),'--state-dir',str(attempt),'--persistent-output',cfg['persistent_output'],'--local-output',cfg['local_output']])
        except Exception as error:atomic(attempt/'pending-guard-error.json',{'type':type(error).__name__,'at':time.time()})
        time.sleep(10)
    raise SystemExit('Pending acquisition identity not resolved; inspect account')


def deploy(attempt,cfg):
    state=json.loads((attempt/'attempt.json').read_text());state['known_hosts']=str(attempt/'known_hosts')
    startup_end=min(time.time()+12*60,json.loads((attempt/'bound-grant.json').read_text())['deadline_epoch']-600)
    while time.time()<startup_end:
        try:
            ready='/workspace/results/ocamo/2026-11-17-online-spatial-formal/bootstrap-'+state['id']+'-ready.json'
            result=ssh(state,'cat '+shlex.quote(ready),timeout=20)
            if json.loads(result)['status']=='READY' and json.loads(result)['pod_id']==state['id']:break
        except Exception:time.sleep(15)
    else:raise TimeoutError('GPU bootstrap did not become ready')
    if cfg.get('recover_failure_before_launch'):
        diagnostic="from pathlib import Path;import json;r=Path('/workspace/results/ocamo/2026-11-17-online-spatial-formal');print(json.dumps({n:(r/n).read_text()[-60000:] for n in ['chain.log','pilot.log'] if (r/n).exists()}))"
        atomic(attempt/'previous-failure-logs.json',json.loads(ssh(state,'python3 -c '+shlex.quote(diagnostic),timeout=20)))
        end=time.time()+900
        while not (attempt/'RECOVERY_RELEASE').exists():
            if time.time()>end:raise TimeoutError('Recovered logs await concrete repair; release GPU')
            time.sleep(5)
    patch=json.loads(Path(cfg['code_patch']).read_text());arguments=patch['command'];assert arguments[-2]=='-c'
    # Stream the source installer over stdin: a complete overlay exceeds normal
    # SSH/exec single-argument limits, and need not be encoded in a shell command.
    command=shlex.join(arguments[:-2]+['-']);ssh(state,command,arguments[-1].encode(),timeout=45)
    # Explicit readback compares every current staged source hash.
    expected=json.loads(Path(cfg['code_hashes']).read_text());script="import hashlib,json;from pathlib import Path; print(json.dumps({n:hashlib.sha256((Path('/opt/management')/n).read_bytes()).hexdigest() for n in "+repr(list(expected))+"}))"
    actual=json.loads(ssh(state,'/opt/venvs/bevfusion/bin/python -B -c '+shlex.quote(script),timeout=20));assert actual==expected
    bound=json.loads((attempt/'bound-grant.json').read_text());guard=json.loads((attempt/'guard-armed.json').read_text())
    formal=json.loads(Path(cfg['formal_config']).read_text());post=json.loads(Path(cfg['cpu_final']).read_text())
    formal['pilot_zero_gate']='/home/bfbaseline/results/online-spatial/pilot-'+state['id']+'/evaluation-zero/zero-prediction-gate.json'
    space=json.loads(post['post-calibration-space.json']);formal['initial_volume_free_bytes']=space['conservative_free_bytes'];formal['persistent_budget_bytes']=space['conservative_free_bytes']-formal['minimum_free_bytes']
    assert formal['persistent_budget_bytes']>=5*1024**3,'Full output estimate lacks required headroom'
    documents={formal['authorization']:bound,formal['guard_receipt']:guard,'/workspace/results/ocamo/2026-11-17-online-spatial-formal/activated-formal-config.json':formal}
    chain="""import json,os,shutil,subprocess,traceback
from pathlib import Path
from ocamo.online_spatial.ops.production import atomic
from ocamo.online_spatial.publish_pilot import main as publish_pilot
root=Path('/workspace/results/ocamo/2026-11-17-online-spatial-formal')
env=dict(os.environ,PYTHONPATH='/opt/management:/opt/bevfusion',OCAMO_EXECUTION_ID=__OWNED_POD_ID__)
try:
 with (root/'pilot.log').open('ab',buffering=0) as log:subprocess.run(['/opt/venvs/bevfusion/bin/python','-B','/opt/management/run_gpu_pilot.py'],env=env,stdout=log,stderr=log,check=True)
 config_path=root/'activated-formal-config.json';configuration=json.loads(config_path.read_text())
 predictions=Path('/home/bfbaseline/results/online-spatial')/('pilot-'+__OWNED_POD_ID__)/'predictions'
 corrected=[p for p in predictions.glob('*/complete.json') if not json.loads(p.read_text())['identity']['zero_correction_check']];assert len(corrected)==1
 completion=json.loads(corrected[0].read_text());samples=len(completion['tokens']);assert samples==79
 durable_root=Path('/workspace/results/ocamo/2026-11-16-online-spatial/e2e/published')/corrected[0].parent.relative_to(Path('/home/bfbaseline/results/online-spatial'))
 assert (durable_root/'complete.json').is_file()
 # Measure the persistent filesystem, whose allocation can differ from home.
 pilot_used=int(subprocess.check_output(['du','-sx','--block-size=1',str(durable_root)],text=True).split()[0])
 projected=int(pilot_used/samples*150475*1.2)+512*1024**2
 volume_used=int(subprocess.check_output(['du','-sx','--block-size=1','/workspace'],text=True).split()[0]);free=150000000000-volume_used
 configuration['initial_volume_free_bytes']=free;configuration['persistent_budget_bytes']=free-configuration['minimum_free_bytes']
 storage={'pilot_samples':samples,'pilot_corrected_allocated_bytes':pilot_used,'projected_full_outputs_with_20_percent_margin_and_512MiB_extra':projected,'conservative_volume_free_bytes':free,'new_output_budget_bytes':configuration['persistent_budget_bytes'],'ephemeral_free_bytes':shutil.disk_usage('/home/bfbaseline').free}
 atomic(root/'storage-admission.json',storage)
 assert projected<=configuration['persistent_budget_bytes'],'Measured output projection exceeds existing volume headroom'
 assert storage['ephemeral_free_bytes']>projected+2*1024**3,'Insufficient temporary container space'
 configuration['prediction_budget_bytes']=configuration['persistent_budget_bytes']-512*1024**2
 atomic(config_path,configuration)
 with (root/('production-'+__OWNED_POD_ID__+'.log')).open('ab',buffering=0) as log:subprocess.run(['/opt/venvs/bevfusion/bin/python','-B','-m','ocamo.online_spatial.ops.production','--config',str(root/'activated-formal-config.json')],env=env,stdout=log,stderr=log,check=True)
except BaseException as error:
 status='PAUSED_RESOURCE_RESERVE' if getattr(error,'returncode',None)==75 else 'FAILED'
 publish_pilot();atomic(root/'outputs/termination-request.json',{'status':status,'pod_id':__OWNED_POD_ID__,'error_type':type(error).__name__});raise
"""
    chain=chain.replace('__OWNED_POD_ID__',repr(state['id']));compile(chain,'remote-chain','exec')
    staging="""import sys,json,os,subprocess
from pathlib import Path
data=json.load(sys.stdin)
for name,value in data['documents'].items():
 p=Path(name);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,indent=2)+'\n')
root=Path('/workspace/results/ocamo/2026-11-17-online-spatial-formal');script=root/'run-chain.py';script.write_text(data['chain'])
env=dict(os.environ,PYTHONPATH='/opt/management:/opt/bevfusion')
log=(root/'chain.log').open('ab',buffering=0)
child=subprocess.Popen(['/opt/venvs/bevfusion/bin/python','-B',str(script)],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
(root/'chain-pid.json').write_text(json.dumps({'pid':child.pid,'pod_id':data['pod_id']}))
print(json.dumps({'pid':child.pid,'pod_id':data['pod_id'],'status':'DETACHED_CHAIN_STARTED'}))
"""
    result=ssh(state,'python3 -c '+shlex.quote(staging),json.dumps({'documents':documents,'chain':chain,'pod_id':state['id']}).encode(),timeout=20)
    atomic(attempt/'deployment.json',json.loads(result))
    # Supervision clock starts with actual formal PREDICTED lines, not bootstrap.
    while time.time()<bound['deadline_epoch']-90:
        probe="""from pathlib import Path
import json,time,subprocess,shutil
r=Path('/workspace/results/ocamo/2026-11-17-online-spatial-formal');p=r/('production-'+__OWNED_POD_ID__+'.log');first=None;events=[]
if p.exists():
 with p.open() as f:
  for line in f:
   if line.startswith('PREDICTED '):events.append(float(line.split()[-1]))
 if events:first=events[0]
out={'epoch':time.time(),'first_formal_inference_epoch':first,'fresh_frames':len(events),'last_formal_inference_epoch':events[-1] if events else None}
out['ephemeral_free_bytes']=shutil.disk_usage('/home/bfbaseline').free
out['host_meminfo']=Path('/proc/meminfo').read_text().splitlines()[:5]
for field,name in [('cgroup_memory_bytes','/sys/fs/cgroup/memory.current'),('cgroup_memory_limit','/sys/fs/cgroup/memory.max')]:
 p=Path(name)
 if p.exists():out[field]=p.read_text().strip()
p=r/'storage-admission.json'
if p.exists():out['storage_admission']=json.loads(p.read_text())
try:out['persistent_output_allocated_bytes']=int(subprocess.check_output(['du','-sx','--block-size=1',str(r/'outputs')],text=True,timeout=5).split()[0])
except Exception:out['persistent_output_allocated_bytes']=None
commits=[]
for p in (r/'outputs/predictions').glob('*/progress.json'):
 try:commits.append(json.loads(p.read_text()))
 except ValueError:pass
out['prediction_commits']=sum(p['committed'] for p in commits);out['last_prediction_epoch']=max([p['epoch'] for p in commits] or [0])
for name in ['progress.json','persisted-readback.json','termination-request.json']:
 p=r/'outputs'/name
 if p.exists():
  data=json.loads(p.read_text())
  if name!='termination-request.json' or data.get('pod_id')==__OWNED_POD_ID__:out[name]=data
try:out['nvidia_smi']=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True,timeout=5).strip()
except Exception as error:out['nvidia_smi']=type(error).__name__
print(json.dumps(out))
"""
        probe=probe.replace('__OWNED_POD_ID__',repr(state['id']))
        observation=json.loads(ssh(state,'python3 -c '+shlex.quote(probe),timeout=20));atomic(attempt/'supervision-latest.json',observation)
        with (attempt/'supervision.jsonl').open('a') as f:f.write(json.dumps(observation)+'\n')
        if 'termination-request.json' in observation:return
        first=observation['first_formal_inference_epoch']
        watchdog=json.loads((attempt/'guard-heartbeat.json').read_text());os.kill(watchdog['pid'],0)
        if first and observation['epoch']-first>=600 and observation.get('prediction_commits',0)>1 and observation['epoch']-observation['last_prediction_epoch']<120 and time.time()-watchdog['epoch']<120 and observation.get('persisted-readback.json',{}).get('status')=='PASS' and observation.get('progress.json',{}).get('status')=='RUNNING':
            from ocamo.online_spatial.ops.supervision_report import write
            write(attempt)
            atomic(attempt/'unattended-admission.json',{'status':'SUPERVISION_COMPLETE','pod_id':state['id'],'seconds_since_first_formal_forward':observation['epoch']-first,'guard_receipt':str(attempt/'guard-armed.json'),'at':time.time()});return
        time.sleep(30)


def watch_locked(config):
    cfg=json.loads(config.read_text());grant=json.loads(Path(cfg['authorization']).read_text());validate_grant(grant,time.time())
    root=Path(cfg['state_dir']);root.mkdir(parents=True,exist_ok=True)
    if (root/'allocation-owned.json').exists():
        previous=json.loads((root/'allocation-owned.json').read_text());prior=Path(previous['attempt'])
        cleaned=json.loads((prior/'cleanup.json').read_text()) if (prior/'cleanup.json').exists() else {}
        if cleaned.get('status')=='DELETED_GET404' and cleaned.get('reason') in ['LOW_FUNDS','BALANCE_STALE']:
            atomic(root/('previous-allocation-'+prior.name+'.json'),previous);(root/'allocation-owned.json').unlink()
        else:raise ValueError('Existing allocation must be reconciled; no duplicate creation')
    last_candidate_epoch=None
    while time.time()<grant['monitoring_deadline_epoch'] and not (root/'STOP').exists():
        heartbeat=json.loads(Path(cfg['inventory_heartbeat']).read_text())
        if time.time()>=heartbeat['deadline_epoch']:raise SystemExit('Configured inventory deadline reached')
        if time.time()-heartbeat['epoch']>120:raise RuntimeError('Inventory watcher heartbeat stale')
        if not Path(cfg['cpu_final']).exists():time.sleep(30);continue
        final=json.loads(Path(cfg['cpu_final']).read_text());assert json.loads(final['calibration-admission.json'])['status']=='PASS'
        assert json.loads(Path(cfg['detector_readiness']).read_text())['status']=='PASS'
        reference=json.loads(Path(cfg['reference_readiness']).read_text());assert reference['status']=='PASS_METADATA_ONLY' and reference['conditions']==25
        if json.loads(final['post-calibration-space.json'])['conservative_free_bytes']<6*1024**3:raise OSError('Insufficient verified storage for acquisition')
        if not heartbeat.get('candidates') or heartbeat['epoch']==last_candidate_epoch:time.sleep(1);continue
        last_candidate_epoch=heartbeat['epoch']
        ledger=json.loads(Path(grant['spend_ledger_path']).read_text()) if Path(grant['spend_ledger_path']).exists() else {'entries':[]}
        remaining=remaining_authorization(grant,ledger)
        if remaining['gpu_compute_remaining_usd']<=0 or remaining['runtime_remaining_seconds']<900:raise SystemExit('Original total authorization exhausted; top-ups do not reset it')
        funding=read_balance();atomic(root/'balance-preallocation.json',funding)
        if funding['balance_usd']<grant['funding_policy']['minimum_start_balance_usd']:time.sleep(60);continue
        catalog=api('GET','catalog/gpus?include=AVAILABILITY&product=POD')['gpus']
        eligible=[g for g in candidates(catalog,ceiling=grant['max_hourly_usd']) if g['id']==grant['preferred_gpu'] or g['id'] in grant['alternatives']]
        if not eligible:time.sleep(30);continue
        chosen=eligible[0];gpu=next(g for g in catalog if g['id']==chosen['id'])
        if not gpu.get('minRam') or not gpu.get('minVcpuCount'):time.sleep(30);continue
        volume=api('GET','network-volumes/'+grant['volume_id']);assert volume['dataCenter']==grant['region'] and volume['size']==150
        attempt=root/uuid.uuid4().hex;attempt.mkdir();state={'name':'ocamo-formal-'+attempt.name[:10],'id':None,'started_epoch':time.time(),'funding_initial_snapshot':funding};atomic(attempt/'attempt.json',state)
        atomic(root/'allocation-owned.json',{'attempt':str(attempt),'name':state['name'],'phase':'SUBMISSION_PENDING'})
        log=(attempt/'guard.log').open('a');guard_process=subprocess.Popen([sys.executable,'-B','-m',__name__ if __name__!='__main__' else 'ocamo.online_spatial.ops.acquire','--config',str(config),'--pending-guard',str(attempt)],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        if Path('/usr/bin/caffeinate').is_file():
            awake=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(guard_process.pid)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
            atomic(attempt/'temporary-awake.json',{'guard_pid':guard_process.pid,'caffeinate_pid':awake.pid,'scope':'ends with owned guard; no permanent setting change'})
        body={'name':state['name'],'cloud':'SECURE','image':cfg['image'],'entrypoint':['/bin/bash','-lc'],'cmd':['bash '+cfg['bootstrap_script']],'disk':30,'ports':['22/tcp'],'startSsh':True,'gpu':{'id':chosen['id'],'count':1,'minCudaVersion':'11.3','minRamPerGpu':gpu['minRam'],'minVcpuCountPerGpu':gpu['minVcpuCount']},'dataCenterIds':['EU-RO-1'],'mounts':{'network':[{'path':'/workspace','volumeId':'p6vb29fmlu'}]}}
        atomic(attempt/'request.json',body)
        try:
            pod=api('POST','pods',body);state['id']=pod['id'];atomic(attempt/'attempt.json',state)
        except urllib.error.HTTPError as error:
            if error.code==400:
                message=error.read().decode(errors='replace')
                if not any(w in message.lower() for w in ['capacity','available','stock','allocation']):raise RuntimeError('Invalid creation request; inspect response')
                matches=[p for p in rows(api('GET','pods')) if p.get('name')==state['name']]
                if not matches:
                    (attempt/'no-allocation-confirmed').write_text(message[:1000])
                    assert json.loads((root/'allocation-owned.json').read_text())['attempt']==str(attempt)
                    (root/'allocation-owned.json').unlink();time.sleep(30);continue
            # Unknown submission result is reconciled only by the prearmed guard.
        except Exception:pass
        atomic(root/'allocation-owned.json',{'attempt':str(attempt),'name':state['name']})
        guard_end=time.time()+120
        while time.time()<guard_end and not (attempt/'guard-armed.json').exists():time.sleep(3)
        if not (attempt/'guard-armed.json').exists():raise RuntimeError('Prearmed controller has not confirmed ownership/guard; no second allocation permitted')
        try:deploy(attempt,cfg)
        except BaseException:
            # Ask the existing exact-id guard to release this owned allocation.
            atomic(attempt/'STOP',{'reason':'deployment failed'})
            raise
        return
    raise SystemExit('Acquisition deadline/STOP; no new resource')


def watch(config):
    cfg=json.loads(config.read_text());root=Path(cfg['state_dir']);root.mkdir(parents=True,exist_ok=True)
    with (root/'acquisition.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return watch_locked(config)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--pending-guard',type=Path);a=p.parse_args()
    if a.pending_guard:pending_guard(a.pending_guard,a.config)
    else:watch(a.config)

if __name__=='__main__':main()
