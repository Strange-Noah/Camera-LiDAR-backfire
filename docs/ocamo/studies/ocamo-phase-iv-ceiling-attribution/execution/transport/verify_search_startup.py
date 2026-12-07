from pathlib import Path
from botocore.session import Session
from botocore.config import Config
import hashlib,json,math,sys

root=Path(__file__).parent
folder=Path(sys.argv[1]) if len(sys.argv)>1 else root/'formal-ii-groups/group-009-016'
job=json.loads((folder/'public.json').read_bytes())['tracks'][0]
s=Session(profile='r2-ocamo').create_client('s3',region_name='auto',endpoint_url='https://<R2_ACCOUNT_ID>.r2.cloudflarestorage.com',config=Config(signature_version='s3v4',s3={'addressing_style':'path'}))
b='ocamo-research'
prefix=job['prefix']+'/'
paths={o['Key'].removeprefix(prefix) for o in s.list_objects_v2(Bucket=b,Prefix=prefix).get('Contents',[])}
def read(name):
    with s.get_object(Bucket=b,Key=prefix+name)['Body'] as body:return body.read()
def sha(raw):return hashlib.sha256(raw).hexdigest()
result={'track':job['track'],'science_objects':len(paths & {task+'.json' for task in job['tasks']})}
if 'EXECUTION_ENVIRONMENT.json' in paths:
    raw=read('EXECUTION_ENVIRONMENT.json');hardware=json.loads(raw)
    assert hardware['track']==job['track'] and hardware['freeze_sha256']==job['freeze']['sha256'] and hardware['module']=='MODULE_II'
    assert hardware['environment']['cpu_model'] and set(hardware['environment']['threads'].values())=={'1'}
    result['hardware']={'key':prefix+'EXECUTION_ENVIRONMENT.json','sha256':sha(raw),'environment':hardware['environment']}
replays=sorted(x for x in paths if x.startswith(('II-00-','II-02-','II-05-')))
if replays:
    item=replays[0]
    raw=read(item);replay=json.loads(raw)
    assert replay['split']=='historical_test' and replay['trajectory']==job['track'] and len(replay['trace'])==40
    _,share,mode,arm=item.removesuffix('.json').split('-')
    assert replay['timing']==mode and replay['arm']==arm
    for i,frame in enumerate(replay['trace']):
        gap=.5 if i==0 else frame['available_time']-replay['trace'][i-1]['available_time']
        slot=.023165933 if share=='00' else gap*int(share)/100
        assert math.isclose(frame['slot_allowance'],slot,rel_tol=1e-7,abs_tol=1e-7)
        if frame['fresh_output']:assert frame['output_time']<=frame['available_time']+slot+1e-6
    result['startup_science_readback']={'key':prefix+item,'sha256':sha(raw),'frames':40}
out=folder/'startup-readback.json' if len(sys.argv)>1 else root/'lane-3-startup-readback.json'
out.write_text(json.dumps(result,indent=2)+'\n')
print('startup',json.dumps(result,sort_keys=True))
