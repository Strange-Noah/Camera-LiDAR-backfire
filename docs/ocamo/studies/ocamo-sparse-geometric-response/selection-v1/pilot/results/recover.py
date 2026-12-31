"""Read-only R2 recovery. Run with the original profile and OCAMO_ENDPOINT. No Pod requests."""
import hashlib,json,os,subprocess,sys,tempfile,shutil,zipfile,io
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import boto3
from botocore.config import Config
here=Path(__file__).resolve().parent
s=boto3.Session(profile_name='r2-ocamo').client('s3',endpoint_url=os.environ['OCAMO_ENDPOINT'],region_name='auto',
  config=Config(signature_version='s3v4',s3={'addressing_style':'path'}))
doc=json.loads((here/'registry.json').read_bytes())
prefix='projects/ocamo/sparse-geometric-response/selection-v1/pilot/sgr-v1-72-b3126ed-01/'
assert __debug__ and doc['prefix']==prefix and doc['bucket']=='ocamo-research'
def metadata(b):return {'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b)}
def read(k,m):
    assert k.startswith(prefix)
    with s.get_object(Bucket=doc['bucket'],Key=k)['Body'] as body:b=body.read()
    assert metadata(b)==m
    return b
def recover():
    with ThreadPoolExecutor(5) as pool:
        results=dict(zip(doc['objects'],pool.map(lambda n:read(prefix+n,doc['objects'][n]),doc['objects'])))
    done=json.loads(results['done.json'])
    assert done['verified'] and done['freeze']==metadata(results['spec.json'])['sha256']==doc['freeze']
    for k,v in done['objects'].items():assert metadata(results[k])==v
    assert metadata(results['done.json'])==json.loads(results['host-readback.json'])['done']
    pack=doc['review_archive']
    blob=read(prefix+pack['file'],{k:pack[k] for k in ('bytes','sha256')})
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        assert not z.testzip() and set(z.namelist())==set(doc['review_files'])
        for k,m in doc['review_files'].items():
            assert z.read(k)==(here/k).read_bytes() and metadata(z.read(k))==m
    source=json.loads(results['source.json'])
    expected=json.loads((here/'source-manifest.json').read_bytes())
    assert set(source['source'])==set(expected)
    for k,v in source['ops'].items():assert (here/'ops'/k).read_bytes()==v.encode()
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        for k,v in source['source'].items():
            b=v.encode()
            assert not Path(k).is_absolute() and '..' not in Path(k).parts
            assert metadata(b)['sha256']==expected[k]['sha256']
            assert hashlib.sha1(b'blob %d\0'%len(b)+b).hexdigest()==expected[k]['git']
            dst=root/'src'/k;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(b)
        for k in ('real','synthetic'):
            folder=root/k;folder.mkdir(mode=0o700)
            rows={Path(n).name:b for n,b in results.items() if n.startswith('real/')} if k=='real' else {
                n:json.dumps(v,sort_keys=True,allow_nan=False,separators=(',',':')).encode()for n,v in json.loads(results['synthetic.json']).items()}
            for n,b in rows.items():
                assert Path(n).name==n
                (folder/n).write_bytes(b)
            mode='train_inner_72_first_six' if k=='real' else k
            got=json.loads(subprocess.check_output([sys.executable,'pilot/readback.py',str(folder),mode],cwd=root/'src'))
            assert got==done[k]
        for name in ['control.py','reduce.py']:shutil.copy(here/'ops'/name,root/name)
        # Supply checked bytes in memory for the reduction. No second batch of sensor downloads.
        sys.path.insert(0,str(root))
        import reduce as reduction
        reduction.inventory=lambda:{k:len(v)for k,v in results.items()}
        reduction.get=lambda key:results[key.removeprefix(prefix)]
        reduction.reduce()
        for k in ('timing.json','environment.txt'):assert (root/'public'/k).read_bytes()==(here/k).read_bytes()
        for n in ('scale.json','forecast.py','figure.py'):shutil.copy(here/n,root/'public'/n)
        for n in ('forecast.py','figure.py'):subprocess.run([sys.executable,n],cwd=root/'public',check=True)
        for k in ('estimate.json','timing.svg'):assert (root/'public'/k).read_bytes()==(here/k).read_bytes()
    print('Verified',len(results),'R2 objects and',len(doc['review_files']),'published files. Both integrity checks and derived artifacts reproduced.')
if __name__=='__main__':recover()
