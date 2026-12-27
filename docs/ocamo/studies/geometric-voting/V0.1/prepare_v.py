"""Trusted metadata job only. Restrict every join to the two fit scenes."""
import io,tarfile,gzip,shutil,hashlib,tempfile,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from cloudio import ensure,enc,fetch,progress,ThreadPoolExecutor,digest

CAM=('CAM_FRONT','CAM_FRONT_RIGHT','CAM_FRONT_LEFT','CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT')
def rigid(x):
    m=np.eye(4)
    m[:3,:3]=Rotation.from_quat(np.roll(np.asarray(x['rotation']),-1)).as_matrix()
    m[:3,3]=x['translation']
    return m
def motion(A,L,C):
    return np.linalg.inv(A)@np.linalg.inv(C)@L@A
def rows(path):
    decoder=json.JSONDecoder()
    with path.open() as f:
        buf=''
        while True:
            data=f.read(1<<20)
            buf+=data
            pos=0
            while pos<len(buf):
                if buf[pos] in ' \r\n\t,[]':
                    pos+=1;continue
                try: r,pos=decoder.raw_decode(buf,pos)
                except ValueError:break
                yield r
            buf=buf[pos:]
            if not data:
                ensure(not buf.strip(),'meta row');break
            ensure(len(buf)<2**24,'long row')
def table(root,job):
    raw=fetch(job['metadata'])
    needed={'scene','sample_data','calibrated_sensor','ego_pose','sample'}
    with tarfile.open(mode='r|gz',fileobj=io.BytesIO(raw)) as f:
        for m in f:
            k=Path(m.name).stem
            if m.isfile() and k in needed and 'v1.0-trainval/' in m.name:
                with (root/k).open('wb') as dst:shutil.copyfileobj(f.extractfile(m),dst)
                needed.remove(k)
    ensure(not needed,'metadata')
def read_index(item):
    # PAX tar inventory has 3 header records per regular file.
    key,obj,src=item
    offset=0; out={}
    for line in gzip.decompress(fetch(src)).splitlines():
        r=json.loads(line)
        n=int(r['size']);p=r['path']
        if '/samples/LIDAR_TOP/' in p:
            out[Path(p).name]=dict(key=key,offset=offset+1536,bytes=n,sha256=r['sha256'])
        offset+=1536+512*((n+511)//512)
    ensure(1024<=obj-offset<=11264,'tar size')
    return out
def prepare(job):
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); table(root,job)
        progress(job,'metadata')
        allowed=job['ordered_fit']
        ensure(len(allowed)==12 and len(set(allowed))==12,'fit split')
        logs={r['token']:r['log_token'] for r in rows(root/'scene') if r['token'] in allowed}
        ensure(len(logs)==12,'scene join')
        chosen=[allowed[0],next((s for s in allowed[1:] if logs[s]!=logs[allowed[0]]),allowed[1])]
        tracks=[job['tracks'][s] for s in chosen]
        tokens={t for x in tracks for t in x['tokens']}
        ensure(len(tokens)==80,'token collision')
        samp={r['token']:r['scene_token'] for r in rows(root/'sample') if r['token'] in tokens}
        ensure(all(samp[t]==s for s,x in zip(chosen,tracks) for t in x['tokens']),'sample join')
        sd={}
        for r in rows(root/'sample_data'):
            if r['sample_token'] in tokens and r['is_key_frame']:
                c=r['filename'].split('/')[-2]
                if c in (*CAM,'LIDAR_TOP'):
                    k=(r['sample_token'],c)
                    ensure(k not in sd,'duplicate')
                    sd[k]=r
        ensure(len(sd)==560,'seven sensors')
        def select(name):
            ids={r[name+'_token'] for r in sd.values()}
            return {r['token']:r for r in rows(root/name) if r['token'] in ids}
        cal=select('calibrated_sensor'); ego=select('ego_pose')
        def mount(r):
            return rigid(cal[r['calibrated_sensor_token']])
        def pose(r):
            x=ego[r['ego_pose_token']]
            ensure(x['timestamp']==r['timestamp'],'clock')
            return rigid(x)
        progress(job,'motion')
        raw={}
        with ThreadPoolExecutor(6) as ex:
            for part in ex.map(read_index,job['lidar_index']):raw.update(part)
        results=[]
        for x in tracks:
            geos={}
            for ch in CAM:
                key=x['by_cam'][ch]['geo_id']
                if key not in geos:
                    geos[key]=json.loads(gzip.decompress(fetch(job['geometry'][key])))['records']
            frame=[];start={};keys=[];q0={};err=0.
            for j,t in enumerate(x['tokens']):
                l=sd[t,'LIDAR_TOP'];A=mount(l);L=pose(l)
                keys.append(raw[Path(l['filename']).name])
                obs=[]
                for ch in CAM:
                    cam=sd[t,ch];B=mount(cam);M=motion(A,L,pose(cam))
                    K=cal[cam['calibrated_sensor_token']]['camera_intrinsic']
                    ctl=x['by_cam'][ch]
                    rec=geos[ctl['geo_id']][j]
                    ensure(rec['sample_token']==t,'token')
                    h=rec['states'][ch]
                    ensure(cam['timestamp']==h['camera_timestamp'] and l['timestamp']==h['timestamp'],'archive time')
                    ensure(np.allclose(K,ctl['K'][j],rtol=0,atol=1e-8),'intrinsic')
                    X=np.linalg.inv(B)@A
                    Q=np.eye(4);Q[:3,:3]=np.array(h['injected_Q'])
                    if not j:start[ch]=X.tolist();q0[ch]=Q[:3,:3].tolist()
                    ensure(np.allclose(X,start[ch],atol=1e-8,rtol=0) and np.allclose(Q[:3,:3],q0[ch],atol=1e-9,rtol=0),'rig change')
                    old=np.linalg.inv(M)@np.linalg.inv(X)@Q
                    err=max(err,float(np.max(abs(old-h['perturbed_camera2lidar']))))
                    obs.append([K,M.tolist(),cam['timestamp'],l['timestamp']])
                frame.append(obs)
            ensure(err<1e-5,'initial pose mismatch')
            ensure(np.all(np.diff([[o[2] for o in row] for row in frame],axis=0)>0),'frame order')
            results.append(dict(id=x['id'],poses=start,Q=q0,packets=frame,keys=keys,max_projection_chain_error=err))
        return dict(selected=results,different_logs=logs[chosen[0]]!=logs[chosen[1]],versions=[np.__version__])

