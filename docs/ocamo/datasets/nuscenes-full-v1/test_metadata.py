"""Private CPU worker. All capabilities come from a short-lived in-memory launch envelope."""
import concurrent.futures as cf
import datetime,hashlib,json,math,os,threading,time
import requests
from urllib.parse import urlsplit
from collections import Counter
BASE=['https://motional-nuscenes.s3.amazonaws.com/public/v1.0/','https://d36yt3mvayqw5m.cloudfront.net/public/v1.0/']
start=time.monotonic()
def clock():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def dump(x):
    return json.dumps(x,separators=(',',':'),sort_keys=True).encode()
def sha(x):
    return hashlib.sha256(x).hexdigest()
def require(ok,reason):
    if not ok: raise ValueError(reason)
def code(e):
    return str(e) if isinstance(e,ValueError) and str(e).replace('_','').isalnum() and len(str(e))<50 else type(e).__name__
local=threading.local()
def fetch(link,data=None,headers=None,kind='R2',expected=None,span='',etag=''):
    if not hasattr(local,'client'): local.client=requests.Session()
    isput=data is not None
    domain=urlsplit(link).hostname
    require((kind=='source' and any(link.startswith(b) for b in BASE)) or (kind=='R2' and domain.endswith('.r2.cloudflarestorage.com') and link.startswith('https://')),'invalid_target')
    with local.client.request('PUT' if isput else 'GET',link,data=data,headers=headers or {},timeout=(12,100),stream=True,allow_redirects=False) as r:
        want=(200,201,204) if isput else ((206,) if span else (200,))
        require(r.status_code in want,kind+('_put_' if isput else '_get_')+str(r.status_code))
        if isput: return r.headers.get('ETag','').strip('"')
        if span:require(r.headers.get('Content-Range','')==span,'wrong_range')
        if etag:require(r.headers.get('ETag','').strip('"')==etag,'source_changed')
        if 'Content-Length' in r.headers:require(int(r.headers['Content-Length'])==expected,'wrong_length')
        body=r.raw.read(expected+1,decode_content=False)
        require(len(body)==expected,'short_read')
        return body
def again(fn,n=5):
    for j in range(n):
        try: return fn(j)
        except Exception as e:
            if j+1>=n:raise
            with lock: errors[code(e)]+=1
            time.sleep(min(12,2**j))
def send(link,value):
    return again(lambda _:fetch(link,data=dump(value)),4)
def describe(b):
    v=memoryview(b)
    return b''.join(hashlib.md5(v[k:k+8388608]).digest() for k in range(0,len(v),8388608))
import io,tarfile
from collections import Counter
def count_meta(blob,split):
    rows=Counter()
    meta={}
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r|gz') as tg:
        for m in tg:
            tail=m.name.split('/')[-1]
            if not m.isfile() or tail not in ('scene.json','sample.json','sample_data.json'):continue
            require(split in m.name,'wrong_split')
            data=tg.extractfile(m)
            if tail=='sample_data.json':
                import re
                for line in data:
                    # Retain only channel counts. Paths, identifiers and scene names stay private.
                    for what,channel in re.findall(rb'"filename"\s*:\s*"(samples|sweeps)/([A-Z_0-9]+)/',line):
                        rows[what.decode()+'/'+channel.decode()]+=1
            else:
                meta[tail]=len(json.load(data))
    require(meta['scene.json']==(850 if split=='v1.0-trainval' else 150),'scene_count')
    require(len(rows)==24 and sum(n for k,n in rows.items() if k.startswith('samples/'))==meta['sample.json']*12,'sample_count')
    return dict(meta=meta,rows=dict(rows))

errors=Counter()
lock=threading.Lock()
d=envelope['file']
s=d['size']
urls=[x+d['name'] for x in BASE]
def verify(i):
    b=fetch(urls[i%2],headers={'Range':'bytes=0-%d'%(s-1),'Accept-Encoding':'identity','If-Match':'"'+d['etag']+'"'},kind='source',expected=s,span=f'bytes 0-{s-1}/{s}',etag=d['etag'])
    x=describe(b)
    require(hashlib.md5(x).hexdigest()+'-'+str(len(x)//16)==d['etag'],'etag_mismatch')
    return dict(file=d,source_verified=True,counts=count_meta(b,'v1.0-test'),sha256=sha(b),utc=clock())
try:result=again(verify,3)
except Exception as e:result={'reason':code(e),'source_verified':False}
result['retries']=dict(errors)
send(envelope['receipt'],result)
print('metadata coverage',result['source_verified'],flush=True)
