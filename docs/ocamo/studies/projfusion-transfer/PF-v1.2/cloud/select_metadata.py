import io, json, pathlib, hashlib, os, time, traceback, requests, sys, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
base=Path('/kaggle/temp/pf12')
base.mkdir(parents=True,exist_ok=True)
def request_url(method,url,**kw):
    for n in range(3):
        try:
            r=requests.request(method,url,timeout=(15,120),**kw)
            r.raise_for_status()
            return r
        except Exception as exc:
            if n==2:
                raise RuntimeError('transfer '+str(getattr(getattr(exc,'response',None),'status_code',0))) from None
            time.sleep(2**n)
def sha(b):return hashlib.sha256(b).hexdigest()
def getkey(key):return request_url('GET',links[key]).content
def emit(name,obj):
    b=json.dumps(obj,sort_keys=True,ensure_ascii=False,indent=2).encode()
    write,read=outlinks[name]
    request_url('PUT',write,data=b).close()
    assert request_url('GET',read).content==b
    print('verified',name,len(b),sha(b),flush=True)
def brief(e):
    return [type(e).__name__,[(Path(v.filename).name,v.lineno) for v in traceback.extract_tb(e.__traceback__)[-5:]]]
import gzip,collections
def audit():
    data=getkey('index')
    assert sha(data)=='bdb0f20f5ff1a63f4f4939f53088ae39b6350b160996fde426ef8a7c8f4a6d3f'
    objects=json.loads(data)['objects']
    def decode(j):
        part=objects[j]
        r=getkey(str(j))
        assert sha(r)==part['members']['sha256']
        hits=[]
        for line in gzip.GzipFile(fileobj=io.BytesIO(r)):
            row=json.loads(line)
            p=row['path']
            if p.endswith('v1.0-trainval_meta.tgz') or ('/v1.0-trainval/' in p and p.rsplit('/',1)[1] in ('sample_data.json','sample.json','log.json','sensor.json','ego_pose.json','scene.json','calibrated_sensor.json')):
                hits.append(dict(id=j,kind=part['kind'],path=p,fields=sorted(row),size=row.get('size'),sha=row.get('sha256')))
        return hits
    with ThreadPoolExecutor(12) as pool:
        found=sum(pool.map(decode,range(len(objects))),[])
    emit('selection.json',dict(n=len(objects),hits=found))
try:audit()
except Exception as exc:emit('failure.json',brief(exc))
