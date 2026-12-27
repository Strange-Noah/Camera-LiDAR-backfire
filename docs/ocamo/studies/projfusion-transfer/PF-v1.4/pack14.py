"""Trusted cloud-only packer. Default development scope. Formal input requires an independent allowlist."""
import hashlib,io,json,os,tarfile,time,traceback,tempfile,shutil,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
from transport import enc,pack_input,unpack,digest
from design import CAM,tasks,conditions,Q,task_names
from prepare import rigid,motion,check_projection
from trusted import seed_table
import numpy as np
from rows14 import rows

def http(url,data=None,expected=None):
    for i in range(5):
        try:
            r=requests.request('GET' if data is None else 'PUT',url,data=data,timeout=(12,140),allow_redirects=False)
            if r.status_code not in (200,201,204):raise IOError('status '+str(r.status_code))
            if expected and digest(r.content)!=expected:raise IOError('hash')
            return r.content
        except Exception:
            if i==4:raise IOError('http') from None
            time.sleep(2**i)
def persist(name,data):
    put,get=env['out'][name]
    http(put,data)
    http(get,expected=digest(data))
    return dict(bytes=len(data),sha256=digest(data))
def status(phase,**kw):
    http(env['state'],enc(dict(phase=phase,elapsed=round(time.monotonic()-start),**kw)))

def fetch(spec):
    return http(spec[0],expected=spec[1])
def read_meta(root):
    data=fetch(env['metadata'])
    needed=set('scene sample sensor calibrated_sensor sample_data ego_pose'.split())
    with tarfile.open(fileobj=io.BytesIO(data),mode='r|gz') as ar:
        for m in ar:
            name=m.name.split('/')[-1].removesuffix('.json')
            if name in needed and m.isfile():
                assert 'v1.0-'+env['split']+'/' in m.name
                with (root/name).open('wb') as f:shutil.copyfileobj(ar.extractfile(m),f)
                needed.remove(name)
    assert not needed
    def table(name):
        with (root/name).open('rb') as f:yield from rows(f)
    return table
def streams():
    full=hashlib.sha256()
    with ThreadPoolExecutor(8) as pool:
        parts=env['parts']
        q={i:pool.submit(fetch,v) for i,v in enumerate(parts[:8])}
        for i in range(len(parts)):
            b=q.pop(i).result()
            if i+8<len(parts):q[i+8]=pool.submit(fetch,parts[i+8])
            full.update(b)
            if i%32==0:status('extract',part=i,total=len(parts))
            yield b
    assert full.hexdigest()==env['archive']
class Reader:
    def __init__(self):
        self.g=streams();self.part=memoryview(b'')
    def read(self,size):
        if not len(self.part):self.part=memoryview(next(self.g,b''))
        b=self.part[:size]
        self.part=self.part[len(b):]
        return b.tobytes()

def build(root,admission=None):
    status('meta')
    read=read_meta(root)
    plan=env['plan']
    if admission is None:
        assert env['split']=='trainval' and all(r['cohort']=='T565' for r in plan.values())
        limit=2
    else:
        assert env['split']=='test' and set(plan)==set(admission) and len(admission)==150
        assert all(r['cohort']=='TEST150' for r in plan.values())
        limit=150
    names=fetch(env['names'])
    pool={names[i:i+16] for i in range(0,len(names),16)}
    scenes={s['token']:s for s in read('scene') if s['name'] in plan}
    samples={s['token']:s for s in read('sample') if s['scene_token'] in scenes}
    cal={x['token']:x for x in read('calibrated_sensor')}
    channels={x['token']:x['channel'] for x in read('sensor')}
    rows_by={k:{} for k in samples}
    for r in read('sample_data'):
        if not r['is_key_frame'] or r['sample_token'] not in samples:continue
        c=channels[cal[r['calibrated_sensor_token']]['sensor_token']]
        if c not in CAM+('LIDAR_TOP',):continue
        if hashlib.sha256(r['filename'].encode()).digest()[:16] in pool:
            m=rows_by[r['sample_token']]
            assert c not in m and r['filename'].startswith('samples/'+c+'/')
            m[c]=r
    ready=[]
    for s in sorted(scenes.values(),key=lambda s:plan[s['name']]['rank']):
        t=s['first_sample_token'];chain=[]
        while t:
            assert t not in chain and samples[t]['scene_token']==s['token']
            assert samples[t]['prev']==(chain[-1] if chain else '')
            chain.append(t);t=samples[t]['next']
        assert len(chain)==s['nbr_samples']==plan[s['name']]['frames'] and chain[-1]==s['last_sample_token']
        if all(len(rows_by[t])==7 for t in chain):ready.append((s['name'],chain))
        if len(ready)==limit:break
    assert len(ready)==limit
    selected=[r for s,seq in ready for t in seq for r in rows_by[t].values()]
    need={r['ego_pose_token'] for r in selected}
    poses={r['token']:r for r in read('ego_pose') if r['token'] in need}
    assert set(poses)==need and all(poses[r['ego_pose_token']]['timestamp']==r['timestamp'] for r in selected)
    targets={r['filename'] for r in selected}
    assert len(targets)==len(selected)
    files={};reader=Reader()
    with tarfile.open(fileobj=reader,mode='r|gz',bufsize=1024*512) as ar:
        for m in ar:
            ar.members.clear()
            k='/'.join(m.name.split('/')[-3:])
            if k in targets:
                assert m.isfile() and k not in files and 0<m.size<16000000
                files[k]=ar.extractfile(m).read()
    while reader.read(1048576):pass
    assert set(files)==targets
    status('geometry')
    results=[]
    for i,(s,seq) in enumerate(ready):
        def rig(t,c):return cal[rows_by[t][c]['calibrated_sensor_token']]
        def pose(r):return rigid(poses[r['ego_pose_token']])
        A=rigid(rig(seq[0],'LIDAR_TOP'))
        B={c:rigid(rig(seq[0],c)) for c in CAM}
        jobs,score=tasks(s,plan[s],env['grid'],A,B,env['freeze'])
        if admission is not None:
            assert plan[s]['rank']==i
            log=scenes[samples[seq[0]]['scene_token']]['log_token']
            for h in score.values():h['log']=digest(log.encode())
        a=conditions(plan[s]['rank'])[0]
        rot=Q(env['grid'],task_names()[a],plan[s]['donors'][a])
        def observations():
            for t in seq:
                l=rows_by[t]['LIDAR_TOP']
                xyz=files[l['filename']]
                assert np.max(abs(A-rigid(rig(t,'LIDAR_TOP'))))<1e-9
                geo={}
                for c in CAM:
                    r=rows_by[t][c]
                    K=np.array(rig(t,c)['camera_intrinsic'])
                    assert np.max(abs(B[c]-rigid(rig(t,c))))<1e-9
                    p=np.frombuffer(xyz,'<f4').reshape(-1,5)[:,:3]
                    assert check_projection(A,B[c],pose(l),pose(r),rot,p,K)>0
                    geo[c]=[r['timestamp'],l['timestamp'],K,motion(A,pose(l),pose(r)),files[r['filename']],[r['width'],r['height']]]
                yield t,xyz,geo,seed_table(s,t,score)
        blob=pack_input(jobs,observations())
        with tarfile.open(fileobj=io.BytesIO(blob),mode='r:') as tar:
            j,it=unpack(tar,len(seq))
            assert len(j)==264 and sum(1 for _ in it)==len(seq)
        rec=persist('input'+str(i),blob)
        rec.update(frames=len(seq),jobs=264,score=persist('score'+str(i),enc(score)))
        if admission is not None:
            rec['rank']=i
            rec['commit']=persist('prepared'+str(i),enc(dict(rec,freeze=env['freeze'])))
            if i%5==4:status('persisted',scenes=i+1)
        results.append(rec)
    return dict(verified=True,packets=results,freeze=env['freeze'],archive=env['archive'],seconds=time.monotonic()-start)
def main(e):
    global env,start
    env=e;start=time.monotonic()
    try:
        with tempfile.TemporaryDirectory() as d:report=build(Path(d))
        persist('report',enc(report))
        status('complete')
    except BaseException as err:
        status('error',kind=type(err).__name__,at=[[Path(x.filename).name,x.lineno] for x in traceback.extract_tb(err.__traceback__)[-6:]])
        raise RuntimeError('pack failed') from None
