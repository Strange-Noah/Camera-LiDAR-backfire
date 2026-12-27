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
def audit():
    raw=getkey('index')
    assert sha(raw)=='e6457c4d9a5c0777dafaefb6ed1810ac86d92b45ab025d45271143c2c98c0c1c'
    files=set()
    for l in gzip.GzipFile(fileobj=io.BytesIO(raw)):
        p=json.loads(l).get('path','')
        if '/samples/' in p and p.startswith('datasets/nuscenes') and p.endswith(('.jpg','.bin')):
            files.add('samples/'+p.split('/samples/',1)[1])
    meta=base/'meta.tgz'
    with request_url('GET',links['meta'],stream=True) as resp,meta.open('wb') as out:
        h=hashlib.sha256()
        for block in resp.iter_content(1048576):
            h.update(block);out.write(block)
    sel=json.loads(getkey('selection'))['hits']
    entry,=[e for e in sel if e['id']==602 and e['kind']=='direct']
    assert meta.stat().st_size==entry['size'] and h.hexdigest()==entry['sha']
    names=['scene','sample','sensor','log','calibrated_sensor','sample_data','ego_pose']
    with tarfile.open(meta,'r|gz') as tar:
        for m in tar:
            short=m.name.rsplit('/',1)[-1]
            if m.isfile() and short in [k+'.json' for k in names]:
                with (base/short).open('xb') as o:shutil.copyfileobj(tar.extractfile(m),o)
    def read(k):
        with (base/(k+'.json')).open('rb') as source:yield from rows(source)
    sensor={s['token']:s['channel'] for s in read('sensor')}
    cal={s['token']:sensor[s['sensor_token']] for s in read('calibrated_sensor') if sensor[s['sensor_token']]=='LIDAR_TOP' or s.get('camera_intrinsic')}
    scene={s['token']:s for s in read('scene') if s['name'] in group}
    assert len(scene)==285
    samples={r['token']:r['scene_token'] for r in read('sample') if r['scene_token'] in scene}
    keys=collections.defaultdict(dict)
    channels=['CAM_FRONT','CAM_FRONT_RIGHT','CAM_FRONT_LEFT','CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT','LIDAR_TOP']
    needed=set()
    for r in read('sample_data'):
        i=r['sample_token']
        if i not in samples or not r['is_key_frame']:continue
        c=cal.get(r['calibrated_sensor_token'])
        if c not in channels:continue
        assert c not in keys[i]
        keys[i][c]=(r['filename'] in files,r['ego_pose_token'],r['timestamp'])
        needed.add(r['ego_pose_token'])
    poses={r['token']:r['timestamp'] for r in read('ego_pose') if r['token'] in needed}
    out={}
    for kind in ('V35','T115','M135'):
        ss={i:x for i,x in scene.items() if group[x['name']]==kind}
        counter=collections.Counter()
        logs=collections.Counter()
        per=collections.Counter()
        dt={c:[] for c in channels[:-1]}
        for i,x in ss.items():
            ids=[k for k,t in samples.items() if t==i]
            assert len(ids)==x['nbr_samples']
            logs[x['log_token']]+=1
            counter['frames']+=len(ids)
            n=n2=0
            for k in ids:
                hit={c for c,(present,token,ts) in keys[k].items() if present}
                per.update(hit)
                counter['complete_metadata']+=int(len(keys[k])==7)
                counter['timing_mismatch']+=sum(int(poses.get(token)!=ts) for c,(present,token,ts) in keys[k].items())
                n+=int(len(hit)==7)
                n2+=int('LIDAR_TOP' in hit and 'CAM_FRONT' in hit)
                if len(hit)==7:
                    for c in dt:dt[c].append((keys[k][c][2]-keys[k]['LIDAR_TOP'][2])/1000.)
            counter['complete7_frames']+=n
            counter['complete7_scenes']+=int(n==len(ids))
            counter['front_lidar_frames']+=n2
            counter['front_lidar_scenes']+=int(n2==len(ids))
        out[kind]=dict(scenes=len(ss),logs=len(logs),max_per_log=max(logs.values()),by_channel={c:per[c] for c in channels},counts=counter,
            dt_ms_median={c:statistics.median(t) if t else None for c,t in dt.items()})
    emit('coverage.json',dict(groups=out,metadata_sha256=h.hexdigest(),unique_paths=len(files),scope='archived filenames + keyframe joins only, no imagery or point records opened'))
try:audit()
except Exception as exc:emit('failure.json',brief(exc))
