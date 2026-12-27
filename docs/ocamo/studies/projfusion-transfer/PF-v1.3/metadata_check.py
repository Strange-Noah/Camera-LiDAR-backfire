links,outlinks,group,sources,conds=[envelope[k] for k in ("links","outlinks","group","sources","conds")]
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
"""Aggregate coverage only. No image, point file or held-out annotation is opened."""
import tarfile,gzip,collections,statistics
def rows(stream):
    # Large nuScenes JSON arrays, incremental decoding.
    import codecs
    stream=codecs.getreader('utf8')(stream)
    token=json.JSONDecoder()
    b=''
    while True:
        chunk=stream.read(2**20)
        b+=chunk
        pos=0
        while pos<len(b):
            if b[pos] in ' \r\n\t,[]':
                pos+=1
                continue
            try:x,end=token.raw_decode(b,pos)
            except ValueError:break
            yield x
            pos=end
        b=b[pos:]
        if not chunk:
            if b.strip():raise ValueError("malformed table")
            break
        if len(b)>16777216:raise ValueError("row size")

import math
from collections import Counter,defaultdict
channels=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT','CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT','LIDAR_TOP')
def valid_vector(x,n):
    return len(x)==n and all(math.isfinite(float(z)) for z in x)
def transform(r):
    return valid_vector(r['translation'],3) and valid_vector(r['rotation'],4) and abs(sum(q*q for q in r['rotation'])-1)<1e-4
def good_cal(r,c):
    if not transform(r):return False
    if c=='LIDAR_TOP':return True
    k=r.get('camera_intrinsic',[])
    return len(k)==3 and all(valid_vector(row,3) for row in k) and k[0][0]>0 and k[1][1]>0
def tables(split):
    a=getkey('meta-'+split)
    assert sha(a)==sources[split]['meta']
    root=base/split
    root.mkdir(exist_ok=True)
    names=set('scene sample sensor calibrated_sensor sample_data log'.split())
    with tarfile.open(fileobj=io.BytesIO(a),mode='r|gz') as tg:
        for m in tg:
            table=m.name.rsplit('/',1)[-1].removesuffix('.json')
            if m.isfile() and table in names:
                assert ('v1.0-'+split+'/') in m.name
                with (root/table).open('wb') as f:shutil.copyfileobj(tg.extractfile(m),f)
                names.remove(table)
    assert not names
    def read(name):
        with (root/name).open('rb') as f:yield from rows(f)
    return read
def get_rotations():
    import numpy as np
    def one(d):
        blob=getkey(d['name'])
        assert sha(blob)==d['manifest_sha256']
        raw=json.loads(blob)
        conditions=raw['condition']
        canonical=json.dumps(conditions,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        assert raw['condition_id']==sha(canonical)==d['condition_id']
        assert set(conditions['cameras'])==set(channels[:-1])
        qq={}
        for cam,z in conditions['cameras'].items():
            q=np.array(z['Q'],dtype=np.float64)
            assert q.shape==(3,3) and np.max(abs(q.T@q-np.eye(3)))<1e-9 and abs(np.linalg.det(q)-1)<1e-9
            qq[cam]=q.tolist()
        return d['name'],qq
    with ThreadPoolExecutor(5) as pool:matrices=dict(pool.map(one,conds))
    assert len(matrices)==25
    emit('rotations.json',matrices)
    return matrices

def stat(split):
    read=tables(split)
    logs={x['token']:x for x in read('log')}
    scenes={x['token']:x for x in read('scene')}
    cs={x['token']:x for x in read('calibrated_sensor')}
    sensor={x['token']:x['channel'] for x in read('sensor')}
    samples={x['token']:x['scene_token'] for x in read('sample')}
    byscene=defaultdict(lambda:defaultdict(set))
    times=defaultdict(list)
    for r in read('sample_data'):
        if not r['is_key_frame']:continue
        scene=samples[r['sample_token']]
        cid=r['calibrated_sensor_token']
        c=sensor[cs[cid]['sensor_token']]
        if c not in channels:continue
        byscene[scene][c].add(cid)
        times[(scene,c)].append(r['timestamp'])
    def ident(x):
        return sha(json.dumps(x,sort_keys=True,separators=(',',':')).encode())
    out=[]
    for st,scene in scenes.items():
        log=logs[scene['log_token']]
        m=byscene[st]
        assert set(m)==set(channels)
        stable=all(len(m[c])==1 for c in channels)
        seq=all(len(set(times[(st,c)]))==scene['nbr_samples'] for c in channels)
        def sig(fields,channels0=channels):
            return ident({c:sorted(ident([cs[q][k] for k in fields]) for q in m[c]) for c in channels0})
        out.append(dict(scene=scene['name'],kind=group.get(scene['name'],'T565'),n=scene['nbr_samples'],
             log=scene['log_token'],file=log['logfile'],vehicle=log['vehicle'],location=log['location'],stable=stable,seq=seq,
             rig=sig(['translation','rotation','camera_intrinsic']),intrinsics=sig(['camera_intrinsic'],channels[:-1]),
             mounts=sig(['translation','rotation']),front=sig(['translation','rotation'],['CAM_FRONT','LIDAR_TOP'])))
    return out
def audit():
    results=stat('trainval')+stat('test')
    assert len(results)==len({x['scene'] for x in results})==1000
    panels={k:[x for x in results if x['kind']==k] for k in ('TEST150','M135','V35','T115','T565')}
    panels['PFtrain']=panels['T115']+panels['T565']
    panels['PFval']=panels['M135']+panels['V35']
    panels['outside_train']=panels['PFval']+panels['TEST150']
    panels['all']=results
    def summarize(px):
        out=dict(n=len(px),frames=sum(x['n'] for x in px),unstable_mounts=sum(not x['stable'] for x in px),
                 bad_distinct_times=sum(not x['seq'] for x in px),locations=Counter(x['location'] for x in px))
        nums=Counter(x['log'] for x in px)
        out['max_scenes_per_log']=max(nums.values())
        out['size_only_effective_logs']=len(px)**2/sum(n*n for n in nums.values())
        for field in ['log','file','vehicle','rig','intrinsics','mounts','front']:
            xs={x[field] for x in px}
            d={'distinct':len(xs)}
            for other in ('PFtrain','PFval','TEST150'):
                ref={x[field] for x in panels[other]}
                d[other]=[len(xs&ref),sum(x[field] in ref for x in px)]
            out[field]=d
        return out
    emit('population.json',{k:summarize(v) for k,v in panels.items()})
    emit('scene_counts.json',{x['scene']:dict(frames=x['n'],cohort=x['kind']) for x in results})
try:
    get_rotations()
except Exception as e:emit('rotation_error.json',brief(e))
try:audit()
except Exception as e:emit('failure.json',brief(e))
