"""Offline unit tests with synthetic bytes, without credentials or sensor files."""
import pathlib,random,json,hashlib,io
root=pathlib.Path(__file__).resolve().parent
worker=(root/'worker.py').read_text()
ctx={'__name__':'test_runner'}
exec(worker,ctx)
b=random.Random(100).randbytes(18*2**20+9)
et=hashlib.md5(ctx['describe'](b)).hexdigest()+'-3'
part=8*2**20
mem={}
def mock(link,data=None,headers=None,kind='R2',expected=None,span='',etag=''):
 if kind=='source':
  a,c=map(int,headers['Range'][6:].split('-'));assert etag==et
  return b[a:c+1]
 if data is not None:mem[link]=data;return ''
 return mem[link]
ctx['fetch']=mock
test={'progress':'p','tasks':[{'receipt':'r','file':{'size':len(b),'etag':et,'name':'example'},'caps':[[str(j),str(j)] for j in range(3)],'chunk':part}],'threads':3,'tag':'x'}
ctx['main'](test)
assert json.loads(mem['r'])['sha256']==hashlib.sha256(b).hexdigest()
test['tasks'][0]['caps'][0][1]=None
ctx['main'](test)
assert json.loads(mem['p'])['bytes_written']==len(b)-part
mem['0']=b'0'*part
ctx['main'](test)
assert json.loads(mem['p'])['failed'][0][1]=='source_etag_mismatch'
print('3/3')

import restore
class TestBucket:
    @staticmethod
    def get_object(Bucket,Key):
        return {'Body':io.BytesIO(mem[Key])}
mem['0']=b[:part]
doc=json.loads(mem['r'])
spec=dict(parts=[dict(key=str(j),index=j,offset=lo,bytes=n,sha256=h) for j,lo,n,h in doc['parts']],size=len(b),sha256=doc['sha256'])
out=io.BytesIO()
assert restore.restore(TestBucket(),'synthetic',spec,out)[0]==len(b)
assert out.getvalue()==b
mem['1']=bytes(part)
try:restore.restore(TestBucket(),'synthetic',spec,None)
except ValueError:pass
else:raise AssertionError("corruption missed")
print('restore and corruption rejection passed')
