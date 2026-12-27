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
def ranged(base,lo,hi,total,etag='',source=False,step=33554432):
    parts=[]
    for a in range(lo,hi+1,step):
        b=min(hi,a+step-1)
        headers={'Range':f'bytes={a}-{b}','Accept-Encoding':'identity'}
        if source:headers['If-Match']='"'+etag+'"'
        parts.append(fetch(base,headers=headers,kind='source' if source else 'R2',expected=b-a+1,span=f'bytes {a}-{b}/{total}',etag=etag))
    return b''.join(parts)
def robust(fn,phase):
    for t in range(14):
        try:return fn(t)
        except Exception as exc:
            error=phase+'_'+code(exc)
            if t>=13:raise ValueError(error) from None
            with lock:errors[error]+=1
            if hasattr(local,'client'):
                local.client.close()
                del local.client
            time.sleep(min(12,1.7**t))
def one(obj,j):
    d=obj['file']; size=d['size']; lo=j*obj['chunk']; hi=min(lo+obj['chunk'],size)-1
    length=hi-lo+1
    get,put=obj['caps'][j]
    hs=None
    if put:
        def download(t):
            route=1 if t in (2,6,9) and d['name']!='v1.0-test_blobs.tgz' else 0
            step=length if t<1 else (33554432 if t<4 else 8388608)
            return ranged(BASE[route]+d['name'],lo,hi,size,d['etag'],True,step)
        body=robust(download,'source')
        hs=sha(body)
        robust(lambda _:fetch(put,data=body),'upload')
        del body
    copy=robust(lambda t:fetch(get,expected=length) if t<2 else ranged(get,0,length-1,length,step=(33554432 if t<6 else 8388608)),'readback')
    digest=sha(copy)
    require(not hs or digest==hs,'write_read_mismatch')
    leaves=describe(copy)
    with lock:
        status['bytes_verified']+=length
        status['parts_verified']+=1
        if put:status['bytes_written']+=length
    return copy,leaves,[j,lo,length,digest]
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
                prefix=b''
                pattern=re.compile(rb'"filename"\s*:\s*"(samples|sweeps)/([A-Z_0-9]+)/')
                for buf in iter(lambda:data.read(4194304),b''):
                    block=prefix+buf
                    for match in pattern.finditer(block):
                        if match.end()<=len(prefix):continue
                        what,channel=match.groups()
                        rows[what.decode()+'/'+channel.decode()]+=1
                    prefix=block[-128:]
            else:
                meta[tail]=len(json.load(data))
    require(meta['scene.json']==(850 if split=='v1.0-trainval' else 150),'scene_count')
    require(len(rows)==24 and sum(n for k,n in rows.items() if k.startswith('samples/'))==meta['sample.json']*12,'sample_count')
    return dict(meta=meta,rows=dict(rows))

import gzip,queue
class Names(io.RawIOBase):
    """Index nonempty member names from the ordered R2 stream, without extracting images."""
    def __init__(self):
        super().__init__()
        self.q=queue.Queue(2)
        self.buf=b''
        self.done=False
        self.names=bytearray()
        self.other=0
        self.empty=0
        self.problem=None
        self.thread=threading.Thread(target=self.work,daemon=True)
        self.thread.start()
    def readable(self):return True
    def readinto(self,b):
        if not self.buf:
            if self.done:return 0
            chunk=self.q.get()
            if chunk is None:
                self.done=True
                return 0
            self.buf=memoryview(chunk)
        n=min(len(self.buf),len(b))
        b[:n]=self.buf[:n]
        self.buf=self.buf[n:]
        return n
    def work(self):
        try:
            stream=io.BufferedReader(self,1048576)
            gz=stream.peek(2)[:2]==b'\x1f\x8b'
            raw=gzip.GzipFile(fileobj=stream,mode='rb') if gz else stream
            with tarfile.open(mode='r|',fileobj=raw,bufsize=262144) as tf:
                for m in tf:
                    tf.members.clear()
                    if not m.isfile():continue
                    parts=m.name.split('/')
                    if len(parts)<3 or parts[-3] not in ('samples','sweeps'):
                        self.other+=1
                        continue
                    if m.size<=0:
                        self.empty+=1
                        continue
                    name='/'.join(parts[-3:])
                    self.names.extend(hashlib.sha256(name.encode()).digest()[:16])
            while raw.read(1048576):pass
        except Exception as e:
            self.problem=code(e)
    def feed(self,b):
        while self.thread.is_alive():
            try:
                self.q.put(b,timeout=.5)
                break
            except queue.Full:pass
    def finish(self,url):
        self.feed(None)
        self.thread.join()
        out=dict(nonempty=len(self.names)//16,empty=self.empty,other=self.other,problem=self.problem)
        if self.problem is None:
            body=bytes(self.names)
            again(lambda _:fetch(url,data=body),5)
            out['sha256']=sha(body)
        return out

def transfer(obj):
    d=obj['file']
    full=hashlib.sha256()
    composite=hashlib.md5()
    scan=Names() if "names" in obj else None
    pieces=[]
    count=0
    with cf.ThreadPoolExecutor(max_workers=threads) as pool:
        q={}
        for j in range(len(obj['caps'])):
            while len(q)<threads*2 and j+len(q)<len(obj['caps']):
                idx=j+len(q)
                q[idx]=pool.submit(one,obj,idx)
            try:body,leaves,row=q.pop(j).result()
            except Exception:
                if scan:scan.feed(None)
                for f in q.values():f.cancel()
                raise
            if scan:scan.feed(body)
            full.update(body)
            composite.update(leaves)
            count+=len(leaves)//16
            pieces.append(row)
            if d['name'].endswith('_meta.tgz'):copy_meta=body
            del body,leaves
    require(sum(x[2] for x in pieces)==d['size'],'file_size')
    require(composite.hexdigest()+'-'+str(count)==d['etag'],'source_etag_mismatch')
    if obj.get('expected_sha256'):require(full.hexdigest()==obj['expected_sha256'],'prior_hash_mismatch')
    doc=dict(file=d,sha256=full.hexdigest(),parts=pieces,source_etag_verified=True,readback_utc=clock(),version=1)
    if d["name"].endswith("_meta.tgz"):
        doc['counts']=count_meta(copy_meta,d['name'][:-9])
    if scan:
        try:doc['members']=scan.finish(obj['names'])
        except Exception as e:doc['members']=dict(problem=code(e))
    send(obj['receipt'],doc)
    return dict(name=d['name'],sha256=full.hexdigest(),receipt=sha(dump(doc)),size=d['size'])
def report(phase):
    with lock:
        v=json.loads(dump(dict(status,phase=phase,utc=clock(),elapsed_s=round(time.monotonic()-start,2),retries=dict(errors))))
    send(progress,v)
    print(phase,v['parts_verified'],v['bytes_verified'],v.get('current'),v['elapsed_s'],flush=True)
def heartbeat():
    while not event.wait(45):
        try:report('running')
        except Exception:pass
def main(envelope):
    global progress,status,errors,lock,event,threads
    progress=envelope['progress']
    threads=envelope['threads']
    lock=threading.Lock()
    event=threading.Event()
    errors=Counter()
    status=dict(tag=envelope['tag'],bytes_written=0,bytes_verified=0,parts_verified=0,accepted=[],failed=[],start_utc=clock(),pid=os.getpid())
    report('start')
    thread=threading.Thread(target=heartbeat,daemon=True)
    thread.start()
    for o in envelope['tasks']:
        name=o['file']['name']
        with lock:status['current']=name
        try:
            answer=transfer(o)
            with lock:status['accepted'].append(answer)
        except Exception as exc:
            with lock:status['failed'].append([name,code(exc)])
        try:report('running')
        except Exception:pass
        if len(status['failed'])>=2 and not status['parts_verified']:break
    event.set()
    thread.join()
    report('incomplete' if status['failed'] else 'complete')
if __name__=='__main__':
    main(envelope)
