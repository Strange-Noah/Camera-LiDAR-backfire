import hashlib,io,json,os,pathlib,subprocess,sys,tarfile,tempfile,time,urllib.request
from importlib.metadata import version
from pathlib import Path

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def restore(ref,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    h=hashlib.sha256()
    total=0
    try:
        with urllib.request.urlopen(urllib.request.Request(ref['url'],headers=ref['headers']),timeout=60) as r, path.open('wb') as f:
            while chunk:=r.read(2**20):
                check()
                h.update(chunk)
                total+=len(chunk)
                if total>ref['bytes']:raise ValueError('Authorized object length exceeded')
                f.write(chunk)
    except TimeoutError:
        raise
    except Exception:
        raise RuntimeError('Failed to restore authorized input '+path.name) from None
    assert (total,h.hexdigest())==(ref['bytes'],ref['sha256'])
    return total,time.monotonic()-start

def put(item, raw):
    try:
        with urllib.request.urlopen(urllib.request.Request(grant['outputs'][item],data=raw,headers={'If-None-Match':'*'},method='PUT'),timeout=60) as r:
            assert r.status==200
    except Exception:
        raise RuntimeError('Conditional R2 write failed for '+item) from None
    return {'bytes':len(raw),'sha256':digest(raw)}

def scalar(x):
    import numpy as np
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)

def encode(data):
    return (json.dumps(data,sort_keys=True,allow_nan=False,default=scalar)+'\n').encode()

def check():
    if time.time()>deadline-120:raise TimeoutError('Protected upload interval')

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
assert not Path('/dev/nvidia0').exists()
f,=Path('/kaggle/input').rglob('ocamo-grants.json')
raw=f.read_bytes()
assert digest(raw)==GRANT_SHA
grant=json.loads(raw)
assert grant['id']==BATCH_ID and grant['module']=='MODULE_III' and grant['split']=='historical_test'
deadline=time.time()+grant['duration']
assert deadline+180<grant['expiry']
receipt={'status':'PROCESS_EXITED','track':grant['track'],'freeze_sha256':grant['freeze_sha256'],'module':'MODULE_III',
         'module_i_verified_sha256':grant['module_i_sha256'],'artifacts':{}}
scratch=Path('/kaggle/temp'); scratch.mkdir(exist_ok=True)
try:
    with tempfile.TemporaryDirectory(dir=scratch,prefix='ocamo-formal-iii-') as tmp:
        root=Path(tmp); output=root/'outputs'; output.mkdir()
        freeze,acceptance,search_acceptance,*inputs=grant['inputs']
        assert freeze['path']=='PRETEST_FREEZE.json' and acceptance['path']=='MODULE_I_READBACK.json'
        restore(freeze,root/freeze['path'])
        restore(acceptance,root/acceptance['path'])
        fr=json.loads((root/freeze['path']).read_bytes())
        prior=json.loads((root/acceptance['path']).read_bytes())
        assert freeze['sha256']==grant['freeze_sha256'] and fr['status']=='FROZEN' and fr['historical_test_authorized']
        assert acceptance['sha256']==grant['module_i_sha256'] and prior['status']=='INDEPENDENT_READBACK_COMPLETE'
        assert prior['freeze_sha256']==freeze['sha256'] and prior['trajectory']==grant['track']
        assert digest(ADAPTER.encode())==grant['adapter_sha256']
        assert search_acceptance['path']=='MODULE_II_READBACK.json'
        restore(search_acceptance,root/search_acceptance['path'])
        search=json.loads((root/search_acceptance['path']).read_bytes())
        assert search['status']=='INDEPENDENT_READBACK_COMPLETE' and search['freeze_sha256']==freeze['sha256'] and search['track']==grant['track']
        receipt['module_ii_verified_sha256']=search_acceptance['sha256']
        sizes=[]
        for ref in inputs:
            name=root/ref['path']
            assert root in name.resolve().parents
            sizes.append(restore(ref,name))
        source=root/'src'
        with tarfile.open(root/'SOURCE.tar.gz') as archive:archive.extractall(source,filter='data')
        for name, text in [('formal_response.py',RESPONSE),('gates_science.py',GATES)]:
            (source/name).write_text(text)
        sys.path.insert(0,str(source))
        seen={t:'PENDING' for t in grant['tasks']}
        for t in grant['reused_tasks']:seen[t]='ACCEPTED'
        generated={}
        def fetch(task,name):
            if (task,name) in generated:return generated[task,name]
            ref=grant['prior_inputs'][task][name]
            return root/ref
        start=time.monotonic()
        def commit(task,payload,artifacts=None):
            assert seen[task]=='PENDING'
            payload.update(split='historical_test',trajectory=grant['track'],historical_test_opened=True)
            encoded=encode(payload)
            result=output/(task+'-result.json'); result.write_bytes(encoded)
            generated[task,'result.json']=result
            files={'result.json':encoded}
            for name,path in (artifacts or {}).items():
                assert Path(name).name==name
                generated[task,name]=path
                files[name]=path.read_bytes()
            raw=io.BytesIO()
            with tarfile.open(fileobj=raw,mode='w:') as tar:
                for name,value in sorted(files.items()):
                    header=tarfile.TarInfo(name);header.size=len(value)
                    tar.addfile(header,io.BytesIO(value))
            receipt['artifacts'][task]=put(task,raw.getvalue())
            seen[task]='UPLOADED'
            print('Module III checkpoint',task,flush=True)
        implementation={'__name__':'ocamo_iii'}
        exec(compile(ADAPTER,'module_iii_adapter.py','exec'),implementation)
        implementation['run'](source,root/'assets',output,freeze['sha256'],grant['track'],seen,check,commit,fetch)
        assert all(s!='PENDING' for s in seen.values())
        receipt.update(status='MODULE_III_TRACK_UPLOAD_COMPLETE',science_seconds=time.monotonic()-start,
            restored_bytes=sum(n for n,_ in sizes),restore_seconds=sum(t for _,t in sizes),packages={p:version(p) for p in ('torch','numpy','scipy')})
except TimeoutError:
    receipt['status']='BOUNDED_STOP'
except Exception as error:
    receipt['status']='ERROR'; receipt['exception']=type(error).__name__
    raise
finally:
    data=encode(receipt)
    put('FORMAL_BATCH_RECEIPT.json',data)
    (Path('/kaggle/working')/'FORMAL_BATCH_RECEIPT.json').write_bytes(data)
