"""Byte-preserving shards for committed prediction files on the network volume.

Scientific readers/writers keep their existing individual files on POSIX home.
Only durable transport changes; existing loose predictions are never removed.
"""
import hashlib,io,json,os,shutil,tarfile
from pathlib import Path
_CACHE={}
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
def atomic_bytes(p,b):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.part')
 with q.open('wb') as f:f.write(b);f.flush();os.fsync(f.fileno())
 q.replace(p)
def manifests(root):
 for p in sorted((root/'bundles').glob('*.json')):
  d=json.loads(p.read_text());assert d['format']=='prediction-tar-v1';yield p,d

def durable_tokens(root):
 tokens={p.name[:-len('.receipt.json')] for p in root.glob('*.receipt.json') if p.with_name(p.name.replace('.receipt.json','.npz')).is_file()}
 for _,d in manifests(root):
  assert (root/'bundles'/d['archive']).is_file();tokens.update(d['tokens'])
 return tokens

def publish_predictions(source,destination):
 destination.mkdir(parents=True,exist_ok=True)
 key=str(destination)
 if key not in _CACHE:_CACHE[key]=durable_tokens(destination)
 done=_CACHE[key];records={}
 for p in source.glob('*.receipt.json'):
  r=json.loads(p.read_text());token=r['token']
  if (source/(token+'.npz')).is_file():records[token]=r
 if not records:return
 # Geometry prefixes are immutable. Copy exactly through the last committed
 # receipt, rather than racing an ever-growing file's mtime.
 end=max(r['geometry']['offset']+r['geometry']['bytes'] for r in records.values())
 src=source/'geometry.jsonl';dst=destination/'geometry.jsonl'
 if not dst.exists() or dst.stat().st_size<end:
  with src.open('rb') as f:prefix=f.read(end)
  assert len(prefix)==end;atomic_bytes(dst,prefix)
 pending=sorted(set(records)-done)
 for start in range(0,len(pending),128):
  tokens=pending[start:start+128];files={};payloads={}
  for token in tokens:
   for suffix in ['.npz','.receipt.json']:
    name=token+suffix;data=(source/name).read_bytes();payloads[name]=data;files[name]=hashlib.sha256(data).hexdigest()
   assert files[token+'.npz']==records[token]['sha256']
   g=records[token]['geometry']
   with dst.open('rb') as f:f.seek(g['offset']);assert hashlib.sha256(f.read(g['bytes'])).hexdigest()==g['sha256']
  bid=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest();directory=destination/'bundles';directory.mkdir(exist_ok=True)
  archive=directory/(bid+'.tar');meta=directory/(bid+'.json')
  if not meta.exists():
   buffer=io.BytesIO()
   with tarfile.open(fileobj=buffer,mode='w') as tar:
    for name,data in sorted(payloads.items()):
     info=tarfile.TarInfo(name);info.size=len(data);info.mtime=0;tar.addfile(info,io.BytesIO(data))
   data=buffer.getvalue();atomic_bytes(archive,data)
   expected=hashlib.sha256(data).hexdigest();assert digest(archive)==expected
   record={'format':'prediction-tar-v1','archive':archive.name,'archive_sha256':expected,'tokens':tokens,'files':files}
   atomic_bytes(meta,(json.dumps(record,separators=(',',':'))+'\n').encode())
  else:assert json.loads(meta.read_text())['files']==files
  done.update(tokens)

def restore_predictions(source,destination):
 destination.mkdir(parents=True,exist_ok=True)
 for p,d in manifests(source):
  archive=p.parent/d['archive'];assert digest(archive)==d['archive_sha256']
  with tarfile.open(archive,'r') as tar:
   members=tar.getmembers();assert {m.name for m in members}==set(d['files'])
   for member in members:
    assert member.isfile() and Path(member.name).name==member.name and member.name.endswith(('.npz','.receipt.json'))
    data=tar.extractfile(member).read();assert hashlib.sha256(data).hexdigest()==d['files'][member.name]
    target=destination/member.name
    if target.exists():assert digest(target)==d['files'][member.name]
    else:atomic_bytes(target,data)

def packed_readback(root):
 for condition in (root/'predictions').glob('*'):
  for p,d in manifests(condition):
   archive=p.parent/d['archive'];assert digest(archive)==d['archive_sha256'];token=d['tokens'][0]
   with tarfile.open(archive,'r') as tar:
    receipt=json.loads(tar.extractfile(token+'.receipt.json').read());payload=tar.extractfile(token+'.npz').read()
   assert hashlib.sha256(payload).hexdigest()==receipt['sha256'];g=receipt['geometry']
   with (condition/'geometry.jsonl').open('rb') as f:f.seek(g['offset']);assert hashlib.sha256(f.read(g['bytes'])).hexdigest()==g['sha256']
   return {'status':'PASS','storage_format':'prediction-tar-v1','token':token,'sha256':receipt['sha256'],'archive_sha256':d['archive_sha256']}
 return None
