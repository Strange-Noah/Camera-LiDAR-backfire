import hashlib,io,json,os,pathlib,sys,tarfile,tempfile,time,urllib.request
from urllib.error import HTTPError
from importlib.metadata import version

def digest(b):return hashlib.sha256(b).hexdigest()
secret=list(pathlib.Path('/kaggle/input').rglob('ocamo-grants.json'))
assert len(secret)==1
raw=secret[0].read_bytes()
assert digest(raw)==GRANT_SHA
g=json.loads(raw)
assert g['id']==BATCH_ID and g['split']=='historical_test' and time.time()+g['duration']+180<g['expiry']
assert not pathlib.Path('/dev/nvidia0').exists()
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
limit=time.time()+g['duration']
def check():
 if time.time()>limit-120:raise TimeoutError('Kaggle execution buffer reached')
def restore(ref,target):
 target.parent.mkdir(parents=True,exist_ok=True)
 h=hashlib.sha256();n=0; t=time.monotonic()
 try:
    with urllib.request.urlopen(urllib.request.Request(ref['url'],headers=ref['headers']),timeout=45) as r,target.open('wb') as f:
       while chunk:=r.read(1024**2):
          check(); n+=len(chunk);assert n<=ref['bytes'];h.update(chunk);f.write(chunk)
 except TimeoutError: raise
 except Exception:raise RuntimeError('Authorized object restore failed for '+target.name) from None
 assert n==ref['bytes'] and h.hexdigest()==ref['sha256'],target.name
 return n,time.monotonic()-t
def put(key,data):
 for attempt in range(3):
    try:
       req=urllib.request.Request(g['outputs'][key],data=data,headers={'If-None-Match':'*'},method='PUT')
       with urllib.request.urlopen(req,timeout=60) as r: assert r.status==200
       return {'bytes':len(data),'sha256':digest(data)}
    except urllib.error.HTTPError as error:
       if error.code==412 and key in g.get('output_readbacks',{}):
          with urllib.request.urlopen(g['output_readbacks'][key],timeout=30) as r:
             if r.read(len(data)+1)==data:
                return {'bytes':len(data),'sha256':digest(data)}
       if error.code not in (408,429,500,502,503,504):break
    except (urllib.error.URLError,TimeoutError,ConnectionError):
       pass
    if attempt<2:time.sleep(2**attempt)
 raise RuntimeError('Conditional R2 write failed for '+key)
def json_scalar(x):
    import numpy as np
    if isinstance(x,np.generic): return x.item()
    raise TypeError('Unsupported scientific receipt value: '+type(x).__name__)
def encode(x):
    return (json.dumps(x,allow_nan=False,sort_keys=True,default=json_scalar)+'\n').encode()
def pack(files):
 data=io.BytesIO()
 with tarfile.open(fileobj=data,mode='w:') as archive:
    for name,b in sorted(files.items()):
       header=tarfile.TarInfo(name);header.size=len(b);archive.addfile(header,io.BytesIO(b))
 return data.getvalue()

pathlib.Path('/kaggle/temp').mkdir(exist_ok=True)
out=pathlib.Path('/kaggle/working')
state={'status':'PENDING','track':g['track'],'freeze_sha256':g['freeze_sha256'],'module':'MODULE_I','historical_test_opened':False}
try:
 with tempfile.TemporaryDirectory(dir='/kaggle/temp',prefix='ocamo-test-') as tmp:
    tmp=pathlib.Path(tmp)
    def inref(ref):
       path=tmp/ref['path']
       if tmp not in path.resolve().parents:raise ValueError('Invalid restoration path')
       return restore(ref,path)
    freeze_ref=g['inputs'][0]
    assert freeze_ref['path']=='PRETEST_FREEZE.json'
    inref(freeze_ref)
    freeze=tmp/'PRETEST_FREEZE.json'
    assert digest(freeze.read_bytes())==g['freeze_sha256']
    frozen=json.loads(freeze.read_bytes())
    assert frozen['status']=='FROZEN' and frozen['historical_test_authorized'] and frozen['formal_adapter_sha256']==digest(FORMAL_PATCH.encode())
    assert g['track'] in range(frozen['population']['tracks'])
    state['historical_test_opened']=True
    started=time.monotonic()
    stats=[inref(ref) for ref in g['inputs'][1:]]
    state['restored_bytes']=sum(x[0] for x in stats)
    state['restore_seconds']=time.monotonic()-started
    source=tmp/'src'; output=tmp/'out'; output.mkdir()
    with tarfile.open(tmp/'SOURCE.tar.gz') as archive:archive.extractall(source,filter='data')
    for name in ('PROTOCOL.md','PROTOCOL_AMENDMENT.md'):
        (source/'phaseiv'/name).write_bytes((tmp/name).read_bytes())
    ns={}
    exec(compile(FORMAL_PATCH,'formal_patch.py','exec'),ns)
    began=time.monotonic()
    path=ns['run_formal'](source,tmp/'assets',output,freeze,g['track'],limit)
    result=json.loads(path.read_bytes())
    assert len(result['probes'])==40 and len(result['online'])==6
    state['science_seconds']=time.monotonic()-began
    required=sorted(p for p in output.rglob('*') if p.is_file() and p.name!='PRETEST_FREEZE.json')
    assert len(list((output/'fixed-matrices').glob('*.npz')))==5 and len(list((output/'online-state').glob('*.npz')))==40
    for item in required:
        rel=item.relative_to(output).as_posix()
        if rel in g['outputs']:
            state.setdefault('artifacts',{})[rel]=put(rel,item.read_bytes())
    assert len(state['artifacts'])==len(required)
    state['status']='MODULE_I_TRACK_UPLOAD_COMPLETE'
except TimeoutError:
 state['status']='BOUNDED_STOP'
except Exception as error:
 state['status']='ERROR'
 state['exception_type']=type(error).__name__
 raise
finally:
 raw=encode(state)
 put('FORMAL_BATCH_RECEIPT.json',raw)
 (out/'FORMAL_BATCH_RECEIPT.json').write_bytes(raw)
