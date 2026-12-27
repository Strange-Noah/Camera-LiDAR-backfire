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
    names=set('scene sample sensor calibrated_sensor sample_data ego_pose'.split())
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
def check(split,old):
    read=tables(split)
    actual={}
    dup=0
    for idx,dg in sources[split]['sets'].items():
        body=getkey('names-'+idx)
        assert sha(body)==dg and len(body)%16==0
        for n in range(0,len(body),16):
            h=body[n:n+16]
            if h in actual:dup+=1
            actual[h]=idx
    print(split,'indexed',len(actual),flush=True)
    def path_id(p):return hashlib.sha256(p.encode()).digest()[:16]
    sensors={s['token']:s['channel'] for s in read('sensor')}
    cal={s['token']:(sensors[s['sensor_token']],good_cal(s,sensors[s['sensor_token']])) for s in read('calibrated_sensor') if sensors[s['sensor_token']] in channels}
    scenes={x['token']:x for x in read('scene')}
    assert len(scenes)==(850 if split=='trainval' else 150)
    target={t:group[x['name']] for t,x in scenes.items() if x['name'] in group}
    assert len(target)==(285 if split=='trainval' else 150)
    keyframes={r['token']:r for r in read('sample')}
    assert len(keyframes)==(34149 if split=='trainval' else 6008)
    selected=defaultdict(dict)
    needed=set()
    missing=Counter()
    found=Counter()
    expected=Counter()
    seen=set()
    repeat=0
    repeated=Counter()
    cross=Counter()
    scene_samples=defaultdict(list)
    for token,r in keyframes.items():scene_samples[r['scene_token']].append(token)
    for r in read('sample_data'):
        f=r['filename']
        p=path_id(f)
        typ='/'.join(f.split('/')[:2])
        expected[typ]+=1
        if p in seen:
            repeat+=1
            repeated[typ]+=1
        if p in prior_split:cross[typ]+=1
        seen.add(p)
        index=actual.get(p)
        if index is None:missing[typ]+=1
        else:found[typ]+=1
        if not r['is_key_frame']:continue
        tok=r['sample_token']
        if keyframes[tok]['scene_token'] not in target:continue
        c,ok=cal.get(r['calibrated_sensor_token'],(None,False))
        if c is None:continue
        assert c not in selected[tok] and typ=='samples/'+c
        pt=r['ego_pose_token']
        needed.add(pt)
        selected[tok][c]=(p in old,index,pt,r['timestamp'],ok)
    poses={r['token']:r['timestamp'] for r in read('ego_pose') if r['token'] in needed and transform(r)}
    bygroup={}
    for cohort in sorted(set(target.values())):
        counts=Counter()
        added=Counter()
        archives=Counter()
        missing_key=Counter()
        logs=set()
        lengths=[]
        for s,g in target.items():
            if g!=cohort:continue
            scene=scenes[s]
            logs.add(scene['log_token'])
            tokens=sorted(scene_samples[s],key=lambda t:keyframes[t]['timestamp'])
            assert len(tokens)==scene['nbr_samples']
            counts['scenes']+=1
            lengths.append(len(tokens))
            prior=after=valid=0
            for j,t in enumerate(tokens):
                frame=keyframes[t]
                assert frame['prev']==(tokens[j-1] if j else '') and frame['next']==(tokens[j+1] if j+1<len(tokens) else '')
                counts['frames']+=1
                k=selected[t]
                prior+=int(len(k)==7 and all(x[0] for x in k.values()))
                after+=int(len(k)==7 and all(x[1] is not None for x in k.values()))
                valid+=int(len(k)==7 and all(ok and poses.get(pt)==ts for _,_,pt,ts,ok in k.values()))
                for c in channels:
                    if c not in k or k[c][1] is None:missing_key[c]+=1
                    elif not k[c][0]:
                        added[c]+=1
                        archives[k[c][1]]+=1
            counts['prior_complete_frames']+=prior
            counts['archive_complete_frames']+=after
            counts['valid_calibration_pose_frames']+=valid
            counts['prior_complete_scenes']+=int(prior==len(tokens))
            counts['archive_complete_scenes']+=int(after==len(tokens))
            counts['ready_metadata_and_paths_scenes']+=int(valid==after==len(tokens))
        bygroup[cohort]=dict(counts=counts,logs=len(logs),min_frames=min(lengths),max_frames=max(lengths),added_files_by_channel=added,added_files_by_archive=archives,missing_files_by_channel=missing_key)
    if split=='test':prior_split.update(seen)
    return dict(repeated_by_sensor=repeated,cross_split_references=cross,groups=bygroup,expected=expected,found=found,missing=missing,unexpected_unique=sum(k not in seen for k in actual),duplicate_members=dup,duplicate_metadata_refs=repeat)
def audit():
    raw=getkey('index')
    assert sha(raw)=='e6457c4d9a5c0777dafaefb6ed1810ac86d92b45ab025d45271143c2c98c0c1c'
    old=set()
    for l in gzip.GzipFile(fileobj=io.BytesIO(raw)):
        p=json.loads(l).get('path','')
        if '/samples/' in p and p.startswith('datasets/nuscenes') and p.endswith(('.jpg','.bin')):
            old.add(hashlib.sha256(('samples/'+p.split('/samples/',1)[1]).encode()).digest()[:16])
    assert len(old)==59881
    result={s:check(s,old) for s in ('test','trainval') if s in sources}
    emit('matched.json',dict(result=result,reference=sources))
prior_split=set()
try:audit()
except Exception as exc:emit('failure.json',brief(exc))
