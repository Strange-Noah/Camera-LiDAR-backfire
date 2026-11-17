"""Independent local cost/deletion guard for one explicitly authorized NEW GPU.

The control host must stay awake and online. This survives chat/SSH interruption,
not host power loss or a prolonged Runpod control-plane outage. No remote API key
is passed to scientific processes.
"""
import argparse,base64,hashlib,json,os,shlex,subprocess,time,tomllib,urllib.request,urllib.error
from pathlib import Path
from ocamo.online_spatial.ops.production import atomic,checked_authorization
from ocamo.online_spatial.ops.funding import read_balance,reserve_decision,record_spend

def api(method,path,data=None):
    key=tomllib.loads((Path.home()/'.runpod/config.toml').read_text())['apikey']
    request=urllib.request.Request('https://api.runpod.io/v2/'+path,method=method,data=json.dumps(data).encode() if data is not None else None,headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=25) as response:raw=response.read()
    return json.loads(raw) if raw else {}


def pod_exec(pod,command,state_dir,timeout=5):
    """Use the existing SSH connection if the optional exec agent is unavailable."""
    try:return api('POST','pods/'+pod['id']+'/exec',{'command':command,'timeoutSeconds':timeout})
    except urllib.error.HTTPError as error:
        if error.code not in (400,404,405,501,502,503):raise
    direct=(pod.get('ssh') or {}).get('direct')
    if not direct:raise RuntimeError('Pod exec agent unavailable and no direct SSH')
    args=['ssh','-i',str(Path.home()/'.ssh/id_ed25519'),'-o','BatchMode=yes','-o','ConnectTimeout=8','-o','StrictHostKeyChecking=accept-new','-o','UserKnownHostsFile='+str(state_dir/'known_hosts'),'-p',str(direct['port']),direct['username']+'@'+direct['host'],shlex.join(command)]
    result=subprocess.run(args,capture_output=True,timeout=timeout+15,check=True)
    return {'stdout':result.stdout.decode(),'stderr':result.stderr.decode(),'exitCode':result.returncode,'transport':'SSH_FALLBACK'}


def confirmed_absent(pod_id):
    """An exec-route404 is not evidence that the billed Pod is gone."""
    try:
        api('GET','pods/'+pod_id)
        return False
    except urllib.error.HTTPError as error:
        if error.code!=404:return False
    try:
        value=api('GET','pods')
        if isinstance(value,list):listed=value
        elif isinstance(value.get('pods'),list):listed=value['pods']
        elif isinstance(value.get('data'),list):listed=value['data']
        else:return False
        return not any(p.get('id')==pod_id for p in listed)
    except Exception:return False


def retrieve_reports(pod,source,destination):
    direct=(pod.get('ssh') or {}).get('direct')
    if not direct:return {'status':'UNVERIFIED','reason':'SSH unavailable; durable outputs remain on volume'}
    script="""import base64,hashlib,json
from pathlib import Path
r=Path(ROOT);paths=[r/n for n in ['owner.json','progress.json','publisher-error.json','completed-index.json','figure-receipt.json']]
paths+=[r.parent/n for n in ['chain.log','pilot.log','storage-admission.json','storage-admission-packed-v1.json','storage-admission-packed-v2.json']]
paths+=list((r/'figures').glob('*'))+list((r/'predictions').glob('*/complete.json'));result={};total=0
for p in paths:
 if not p.is_file() or p.is_symlink():continue
 data=p.read_bytes();total+=len(data)
 if total>25*1024**2:raise ValueError('Bounded report retrieval exceeds25MiB; volume originals retained')
 result[(str(p.relative_to(r)) if r in p.parents else 'execution-logs/'+p.name)]={'sha256':hashlib.sha256(data).hexdigest(),'base64':base64.b64encode(data).decode()}
for p in r.parent.glob('production-*.log'):
 data=p.read_bytes()[-200000:];result['execution-logs/'+p.name]={'sha256':hashlib.sha256(data).hexdigest(),'base64':base64.b64encode(data).decode()}
print(json.dumps(result))
""".replace('Path(ROOT)','Path('+repr(source)+')')
    command=['ssh','-i',str(Path.home()/'.ssh/id_ed25519'),'-o','BatchMode=yes','-o','ConnectTimeout=8','-o','StrictHostKeyChecking=accept-new','-o','UserKnownHostsFile='+str(destination.parent/'known_hosts'),'-p',str(direct['port']),direct['username']+'@'+direct['host'],'python3 -c '+shlex.quote(script)]
    response=subprocess.run(command,capture_output=True,timeout=25,check=True)
    returned=json.loads(response.stdout);destination.mkdir(parents=True,exist_ok=True)
    for name,record in returned.items():
        relative=Path(name);assert not relative.is_absolute() and '..' not in relative.parts
        data=base64.b64decode(record['base64']);assert hashlib.sha256(data).hexdigest()==record['sha256']
        target=destination/relative;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():assert hashlib.sha256(target.read_bytes()).hexdigest()==record['sha256']
        else:target.write_bytes(data)
    return {'status':'RETRIEVED_AND_HASH_VERIFIED','files':{n:r['sha256'] for n,r in returned.items()},'raw_prediction_arrays':'retained remotely; not bulk-downloaded'}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--authorization',type=Path,required=True);p.add_argument('--creation-receipt',type=Path,required=True);p.add_argument('--state-dir',type=Path,required=True);p.add_argument('--persistent-output',required=True);p.add_argument('--local-output',required=True);a=p.parse_args()
    g=json.loads(a.authorization.read_text());created=json.loads(a.creation_receipt.read_text())
    assert g['enabled'] is True and g['scope']=='online-spatial-formal-25'
    assert g['pod_id']==created['id'] and created['created_by']=='online-spatial-formal-acquisition'
    assert a.persistent_output.startswith('/workspace/results/ocamo/') and a.local_output.startswith('/home/bfbaseline/results/')
    pod_id=g['pod_id'];pod=api('GET','pods/'+pod_id)
    assert pod['name']==created['name'] and pod['gpu'] and pod['cost']<=g['max_hourly_usd']
    assert {'path':'/workspace','volumeId':g['volume_id']} in pod['mounts']['network']
    receipt={'status':'ARMED','pod_id':pod_id,'pid':os.getpid(),'deadline_epoch':g['deadline_epoch']-180,'mechanism':'independent local process; awake/online control host required'}
    deadline=checked_authorization(g,receipt,time.time());atomic(a.state_dir/'guard-armed.json',receipt)
    marker=str(Path(a.persistent_output)/'termination-request.json')
    policy=g.get('funding_policy');funds=g.get('funding_initial_snapshot');last_balance_poll=0;stop_reason='COMPLETION_OR_RUNTIME_LIMIT'
    while time.time()<deadline:
        if (a.state_dir/'STOP').exists():break
        try:
            if policy:
                if time.time()-last_balance_poll>=policy['poll_seconds']:
                    last_balance_poll=time.time()
                    try:
                        fresh=read_balance()
                        if funds and fresh['balance_usd']>funds['balance_usd']+.01:
                            with (a.state_dir/'funding-events.jsonl').open('a') as log:log.write(json.dumps({'event':'BALANCE_INCREASE_OBSERVED','old_balance':funds['balance_usd'],'new_balance':fresh['balance_usd'],'epoch':fresh['epoch']})+'\n')
                        funds=fresh;atomic(a.state_dir/'balance-latest.json',funds)
                    except Exception as error:atomic(a.state_dir/'balance-read-error.json',{'type':type(error).__name__,'epoch':time.time()})
                decision=reserve_decision(funds,time.time(),g['actual_hourly_usd']+policy['baseline_hourly_usd']+.01,policy)
                atomic(a.state_dir/'funding-guard.json',decision)
                if decision['reason']!='OK':
                    stop_reason=decision['reason'];atomic(a.state_dir/'funding-stop.json',dict(decision,epoch=time.time()))
                    code="from pathlib import Path;p=Path('/home/bfbaseline/results/ocamo-resource-stop');p.parent.mkdir(parents=True,exist_ok=True);p.write_text('RESOURCE_RESERVE')"
                    try:pod_exec(pod,['python3','-c',code],a.state_dir,5)
                    except Exception:pass
                    grace_end=min(deadline,time.time()+90)
                    while time.time()<grace_end:
                        code='from pathlib import Path;import json;p=Path('+repr(marker)+');d=json.loads(p.read_text()) if p.exists() else {};print("DRAINED" if d.get("pod_id")=='+repr(pod_id)+' else "WAIT")'
                        try:
                            result=pod_exec(pod,['python3','-c',code],a.state_dir,5)
                            if result.get('stdout','').strip()=='DRAINED':break
                        except Exception:pass
                        time.sleep(5)
                    break
            pod=api('GET','pods/'+pod_id)
            atomic(a.state_dir/'guard-heartbeat.json',{'pod_id':pod_id,'pid':os.getpid(),'epoch':time.time(),'deadline_epoch':deadline})
            if pod['status']=='EXITED':break
            code='from pathlib import Path; import json; p=Path('+repr(marker)+'); d=json.loads(p.read_text()) if p.exists() else {}; print("TERMINATION_REQUESTED" if d.get("pod_id")=='+repr(pod_id)+' else "CONTINUE")'
            result=pod_exec(pod,['/opt/venvs/bevfusion/bin/python','-B','-c',code],a.state_dir,5)
            if result.get('stdout','').strip()=='TERMINATION_REQUESTED':break
        except urllib.error.HTTPError as error:
            if error.code==404 and confirmed_absent(pod_id):
                record_spend(g,time.time(),stop_reason);atomic(a.state_dir/'cleanup.json',{'status':'DELETED_GET404','pod_id':pod_id});return
            # Bootstrap may not yet have Python/exec ready. Deadline still runs.
        except Exception as error:atomic(a.state_dir/'last-read-error.json',{'type':type(error).__name__,'at':time.time()})
        time.sleep(min(30,max(0,deadline-time.time())))
    for attempt in range(12):
        try:
            pod=api('GET','pods/'+pod_id);assert pod['name']==created['name']
            try:
                code='from pathlib import Path; from ocamo.online_spatial.publish_pilot import main; main();main(Path('+repr(a.local_output)+'),Path('+repr(a.persistent_output)+'))'
                pod_exec(pod,['env','PYTHONPATH=/opt/management:/opt/bevfusion','/opt/venvs/bevfusion/bin/python','-B','-c',code],a.state_dir,15)
            except Exception:pass
            if attempt==0:
                try:retrieval=retrieve_reports(pod,a.persistent_output,a.state_dir/'collected-results')
                except Exception as error:retrieval={'status':'UNVERIFIED','error_type':type(error).__name__,'source':a.persistent_output}
                atomic(a.state_dir/'retrieval.json',retrieval)
            if pod['status']!='EXITED':api('POST','pods/'+pod_id+'/action',{'action':'stop'})
            api('DELETE','pods/'+pod_id)
            try:api('GET','pods/'+pod_id)
            except urllib.error.HTTPError as error:
                if error.code!=404 or not confirmed_absent(pod_id):raise
                record_spend(g,time.time(),stop_reason);atomic(a.state_dir/'cleanup.json',{'status':'DELETED_GET404','pod_id':pod_id,'at':time.time(),'reason':stop_reason,'original_volume_preserved':g['volume_id']});return
        except urllib.error.HTTPError as error:
            if error.code==404 and confirmed_absent(pod_id):
                record_spend(g,time.time(),stop_reason);atomic(a.state_dir/'cleanup.json',{'status':'DELETED_GET404','pod_id':pod_id,'reason':stop_reason});return
        except Exception as error:atomic(a.state_dir/'cleanup-error.json',{'type':type(error).__name__,'attempt':attempt,'at':time.time()})
        time.sleep(10)
    raise SystemExit('GPU deletion NOT CONFIRMED; control-host intervention required')

if __name__=='__main__':main()
