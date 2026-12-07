"""Prepare a private CPU session solely for independent R2 readback."""
import hashlib,json,os,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from botocore.config import Config
from botocore.session import Session

os.umask(0o077)
here=Path(__file__).parent
source_folder=here/'formal-groups'/os.environ.get('OCAMO_READBACK_BATCH','group-075-086')
assert source_folder.resolve().parent==(here/'formal-groups').resolve()
old=json.loads((source_folder/'public.json').read_bytes())
freeze=old['freeze']
bucket='ocamo-research'
cli=Session(profile='r2-ocamo').create_client('s3',region_name='auto',endpoint_url='https://<R2_ACCOUNT_ID>.r2.cloudflarestorage.com',config=Config(signature_version='s3v4',s3={'addressing_style':'path'},connect_timeout=8,read_timeout=15,retries={'total_max_attempts':2}))
lease=5400
def signed(operation,key,**headers):
    return cli.generate_presigned_url(operation,Params=dict(Bucket=bucket,Key=key,**headers),ExpiresIn=lease)
def prepare(row):
    prefix=row['prefix']
    key=prefix+'/FORMAL_BATCH_RECEIPT.json'
    with cli.get_object(Bucket=bucket,Key=key)['Body'] as f:raw=f.read()
    receipt=json.loads(raw)
    assert receipt['track']==row['track'] and receipt['freeze_sha256']==freeze['sha256']
    assert receipt['status']=='MODULE_I_TRACK_UPLOAD_COMPLETE' and len(receipt['artifacts'])==51
    canonical=prefix+'/FORMAL_MODULE_I_READBACK.json'
    gets={k:{'url':signed('get_object',k)} for k in [key,canonical,*(prefix+'/'+item for item in receipt['artifacts'])]}
    gets[key]['sha256']=hashlib.sha256(raw).hexdigest()
    return gets,{canonical:signed('put_object',canonical,IfNoneMatch='*')}
ordinals=list(map(int,sys.argv[1:])) or list(range(77,87))
tracks=[row for row in old['tracks'] if row['track'] in ordinals]
assert list(sorted(ordinals))==[row['track'] for row in tracks]
with ThreadPoolExecutor(3) as pool:
    entries=list(pool.map(prepare,tracks))
grants={'freeze':freeze,'tracks':tracks,'gets':{},'puts':{}}
for gets,puts in entries:
    grants['gets'].update(gets)
    grants['puts'].update(puts)
raw=json.dumps(grants,separators=(',',':')).encode()
sha=hashlib.sha256(raw).hexdigest()
adapter="""import urllib.request,urllib.error
from botocore.exceptions import ClientError
from botocore.response import StreamingBody
grant,=Path('/kaggle/input').rglob('ocamo-grants.json')
raw_grant=grant.read_bytes()
assert hashlib.sha256(raw_grant).hexdigest()==GRANT_SHA
assert not Path('/dev/nvidia0').exists()
queue=json.loads(raw_grant)
bucket='ocamo-research'
def request(url,**kwargs):
    try:
        return urllib.request.urlopen(urllib.request.Request(url,**kwargs),timeout=30)
    except urllib.error.HTTPError as error:
        raise ClientError({'Error':{'Code':str(error.code)}},'readback') from None
    except urllib.error.URLError:
        raise ReadTimeoutError(endpoint_url='r2') from None
class ReadbackClient:
    def get_object(self,Bucket,Key):
        assert Bucket==bucket
        response=request(queue['gets'][Key]['url'])
        return {'Body':StreamingBody(response,int(response.headers['Content-Length']))}
    def put_object(self,Bucket,Key,Body,IfNoneMatch):
        assert Bucket==bucket and IfNoneMatch=='*'
        with request(queue['puts'][Key],data=Body,headers={'If-None-Match':'*'},method='PUT') as r:
            assert r.status==200
client=ReadbackClient()
folder=Path('/kaggle/working')
"""
source=(here/'group_collect.py').read_text()
a=source.index('folder=Path(sys.argv[1])')
b=source.index('\ndef get(key):',a)
source=f'GRANT_SHA={sha!r}\n'+source[:a]+adapter+source[b:]
needle='        receipt_raw=get(prefix+\'/FORMAL_BATCH_RECEIPT.json\')'
assert source.count(needle)==1
source=source.replace(needle,needle+"\n        assert sha(receipt_raw)==queue['gets'][prefix+'/FORMAL_BATCH_RECEIPT.json']['sha256']")
source=source.replace("out=[prior_or_verify(q) for q in queue['tracks']]","""out=[]
for q in queue['tracks']:
    out.append(prior_or_verify(q))
    print(q['track'], out[-1]['status'], flush=True)""")
compile(source,'readback.py','exec')
label=f'{tracks[0]["track"]:03}-{tracks[-1]["track"]:03}'
folder=here/f'formal-readback-{label}'
for p in ('grant','grant-readback','kernel'):(folder/p).mkdir(parents=True,exist_ok=True)
dataset=f'mathewzhou/ocamo-iv-readback-{label}-{int(time.time())}-grant'
slug='mathewzhou/ocamo-phase-iv-independent-r2-readback'
(folder/'grant/ocamo-grants.json').write_bytes(raw)
(folder/'grant/dataset-metadata.json').write_text(json.dumps({'id':dataset,'title':dataset.split('/')[-1],'licenses':[{'name':'other'}]}))
(folder/'kernel/kernel-metadata.json').write_text(json.dumps({'id':slug,'title':'OCaMo Phase IV Independent R2 Readback','code_file':'qualification.ipynb','language':'python','kernel_type':'notebook','is_private':True,'enable_gpu':False,'enable_tpu':False,'enable_internet':True,'dataset_sources':[dataset]}))
(folder/'kernel/qualification.ipynb').write_text(json.dumps({'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3'}},'cells':[{'id':'formal-readback','cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':source}]}))
(folder/'public.json').write_text(json.dumps({'id':dataset.split('/')[-1],'dataset':dataset,'notebook':slug,'module':'MODULE_I_READBACK','tracks':tracks,'freeze':freeze,'expiry':int(time.time())+lease,'transport_sha256':hashlib.sha256(source.encode()).hexdigest()}))
print(folder)
