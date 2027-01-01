from discover import *
import re,collections,gzip
sys.path.insert(0,str(HERE/'src/screen'))
from stage import *
def sub(ref):
 p=dict(Bucket=B,Key=ref['key']);start=ref.get('offset')
 if start is not None:p['Range']='bytes=%d-%d'%(start,start+ref['bytes']-1)
 r=s.get_object(**p)
 if start is not None:assert r['ResponseMetadata']['HTTPStatusCode']==206
 b=r['Body'].read()
 assert len(b)==ref['bytes'] and sha(b)==ref['sha256']
 return b
def keys(x):return (list(x)[:18] if isinstance(x,dict) else (len(x),keys(x[0]) if x else '') if isinstance(x,list) else type(x).__name__)
