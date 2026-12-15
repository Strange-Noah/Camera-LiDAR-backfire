from store15 import *
import tarfile,io,zipfile,numpy as np,struct,zlib,ast
with tarfile.open(fileobj=io.BytesIO(read(load('ctrl.json')['source']))) as tar:
 for m in tar:
  if m.name.endswith(('diagnostics.py','descriptors.py','pilot.py','networks.py','features.py')) and m.isfile():Path('frozen-'+m.name.replace('/','_')).write_bytes(tar.extractfile(m).read())
def limited(ref,start,length):
 return raw(ref['key'],f"bytes={start}-{start+length-1}")
def extract(ref):
 b=limited(ref,ref['bytes']-65536,65536)
 off=struct.unpack_from('<I',b,b.rindex(b'PK\x05\x06')+16)[0]
 z=zipfile.ZipFile(io.BytesIO(b))
 print([(m.filename,m.file_size) for m in z.infolist()][:36])
 def part(m):
  k=m.filename[:-4];o=m.header_offset+ref['bytes']-65536
  data=limited(ref,o,min(800000,ref['bytes']-o))
  assert data[:4]==b'PK\x03\x04'
  y=30+sum(struct.unpack_from('<HH',data,26));data=data[y:y+m.compress_size]
  if m.compress_type==8:data=zlib.decompressobj(-15).decompress(data,2000000)
  f=io.BytesIO(data);version=np.lib.format.read_magic(f);shape,order,dt=np.lib.format.read_array_header_1_0(f)
  assert not order and not dt.hasobject
  if shape==():return k,np.frombuffer(f.read(),dtype=dt)[0]
  n=min(shape[0],4800);width=int(np.prod(shape[1:]))
  print(k,shape,dt,flush=True)
  return k,np.frombuffer(f.read(),count=n*width,dtype=dt).reshape((n,)+shape[1:])
 return dict(ThreadPoolExecutor(4).map(part,[m for m in z.infolist() if m.filename[:-4] in ['counts','identity','module_XS','module_XV','module_XJ','feature_ids','teacher']]))
a=load('MATCHED_LEARNING_SOURCE.json')['caches'][84]
x=extract(a['ref']);assert str(x['identity'])==a['token'];np.savez('small-audit.npz',**x)
