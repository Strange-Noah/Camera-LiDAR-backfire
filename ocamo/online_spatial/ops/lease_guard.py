"""Independent local cost/deletion guard for one explicitly authorized NEW GPU.

The control host must stay awake and online. This survives chat/SSH interruption,
not host power loss or a prolonged Runpod control-plane outage. No remote API key
is passed to scientific processes.
"""
import argparse,json,time,tomllib,urllib.request,urllib.error
from pathlib import Path
from ocamo.online_spatial.ops.production import atomic,checked_authorization

def api(method,path,data=None):
    key=tomllib.loads((Path.home()/'.runpod/config.toml').read_text())['apikey']
    request=urllib.request.Request('https://api.runpod.io/v2/'+path,method=method,data=json.dumps(data).encode() if data is not None else None,headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=25) as response:raw=response.read()
    return json.loads(raw) if raw else {}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--authorization',type=Path,required=True);p.add_argument('--creation-receipt',type=Path,required=True);p.add_argument('--state-dir',type=Path,required=True);p.add_argument('--persistent-output',required=True);p.add_argument('--local-output',required=True);a=p.parse_args()
    g=json.loads(a.authorization.read_text());created=json.loads(a.creation_receipt.read_text())
    assert g['enabled'] is True and g['scope']=='online-spatial-formal-25'
    assert g['pod_id']==created['id'] and created['created_by']=='online-spatial-formal-acquisition'
    assert a.persistent_output.startswith('/workspace/results/ocamo/') and a.local_output.startswith('/home/bfbaseline/results/')
    pod_id=g['pod_id'];pod=api('GET','pods/'+pod_id)
    assert pod['name']==created['name'] and pod['gpu'] and pod['cost']<=g['max_hourly_usd']
    assert {'path':'/workspace','volumeId':g['volume_id']} in pod['mounts']['network']
    receipt={'status':'ARMED','pod_id':pod_id,'deadline_epoch':g['deadline_epoch']-60,'mechanism':'independent local process; awake/online control host required'}
    deadline=checked_authorization(g,receipt,time.time());atomic(a.state_dir/'guard-armed.json',receipt)
    marker=str(Path(a.persistent_output)/'termination-request.json')
    while time.time()<deadline:
        try:
            pod=api('GET','pods/'+pod_id)
            if pod['status']=='EXITED':break
            result=api('POST','pods/'+pod_id+'/exec',{'command':['/opt/venvs/bevfusion/bin/python','-B','-c','from pathlib import Path; print("TERMINATION_REQUESTED" if Path('+repr(marker)+').is_file() else "CONTINUE")'],'timeoutSeconds':5})
            if 'TERMINATION_REQUESTED' in json.dumps(result):break
        except urllib.error.HTTPError as error:
            if error.code==404:atomic(a.state_dir/'cleanup.json',{'status':'DELETED_GET404','pod_id':pod_id});return
            # Bootstrap may not yet have Python/exec ready. Deadline still runs.
        except Exception as error:atomic(a.state_dir/'last-read-error.json',{'type':type(error).__name__,'at':time.time()})
        time.sleep(min(30,max(0,deadline-time.time())))
    for attempt in range(12):
        try:
            pod=api('GET','pods/'+pod_id);assert pod['name']==created['name']
            try:
                code='from pathlib import Path; from ocamo.online_spatial.publish_pilot import main; main(Path('+repr(a.local_output)+'),Path('+repr(a.persistent_output)+'))'
                api('POST','pods/'+pod_id+'/exec',{'command':['env','PYTHONPATH=/opt/management:/opt/bevfusion','/opt/venvs/bevfusion/bin/python','-B','-c',code],'timeoutSeconds':15})
            except Exception:pass
            if pod['status']!='EXITED':api('POST','pods/'+pod_id+'/action',{'action':'stop'})
            api('DELETE','pods/'+pod_id)
            try:api('GET','pods/'+pod_id)
            except urllib.error.HTTPError as error:
                if error.code!=404:raise
                atomic(a.state_dir/'cleanup.json',{'status':'DELETED_GET404','pod_id':pod_id,'at':time.time(),'original_volume_preserved':g['volume_id']});return
        except urllib.error.HTTPError as error:
            if error.code==404:atomic(a.state_dir/'cleanup.json',{'status':'DELETED_GET404','pod_id':pod_id});return
        except Exception as error:atomic(a.state_dir/'cleanup-error.json',{'type':type(error).__name__,'attempt':attempt,'at':time.time()})
        time.sleep(10)
    raise SystemExit('GPU deletion NOT CONFIRMED; control-host intervention required')

if __name__=='__main__':main()
