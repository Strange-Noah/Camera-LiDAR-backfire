"""Private worker input adapter. No model files, validation or test grants."""
import gzip,io,json,os,time,urllib.request,importlib.util
from concurrent.futures import ThreadPoolExecutor
from geometry import *
from plan import TRACKS,CLOCK_TRACKS,REG,N,enc
from stage import MOTION

def validate_cal(cal):
    v=np.asarray(cal['directions'],float)
    insist(v.shape==(13,3) and np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-9,rtol=0)
         and (abs(v@v.T-np.eye(13))<1-1e-9).all(),'directions')
    for k in ('s_a','s_c'):
        z=np.asarray(cal[k],float)
        insist(z.shape==(3,) and (z>0).all() and np.isfinite(z).all(),'scale')
    insist(len(cal['source_sha256'])==64,'calibration provenance')
    return {**cal,'vectors':np.tile(v,(3,1))*np.repeat(np.deg2rad([.01,.1,.5]),13)[:,None]}

def load_grant(folder,digest,i):
    b=(folder/'index.json').read_bytes()
    insist(sha(b)==digest and i in TRACKS,'bad grant index')
    x=(folder/f'{i}.json').read_bytes()
    insist(sha(x)==json.loads(b)[str(i)],'bad grant digest')
    g=json.loads(x)
    insist(g['registration']==REG and g['meta']['i']==i,'bad track')
    return g
def fetch(folder,digest,i,cache,clock,tick):
    g=load_grant(folder,digest,i)
    names=['geometry']+[k+str(j) for j in range(N) for k in (('im','x','pc') if clock else ('im','x'))]
    insist(not clock or (i in CLOCK_TRACKS and 'packets' in g['meta']),'missing raw clock data')
    def get(name):
        tick()
        ref=g['objects'][name]
        fp=cache/ref['sha256']
        insist(len(fp.name)==64 and set(fp.name)<=set('0123456789abcdef'),'hash')
        if fp.is_file():
            b=fp.read_bytes()
        else:
            insist(ref['url'].startswith('https://') and time.time()<g['expiry'],'grant expired')
            for n in range(3):
                try:
                    req=urllib.request.Request(ref['url'],headers=ref['headers'])
                    with urllib.request.urlopen(req,timeout=40) as f:
                        if ref['headers']:
                            insist(f.status==206,'range')
                        b=f.read(ref['size']+1)
                    break
                except (OSError,TimeoutError):
                    if n==2:
                        raise RuntimeError('input unavailable '+name) from None
                    time.sleep(2**n)
                    tick()
        insist(len(b)==ref['size'] and sha(b)==ref['sha256'],'bad input '+name)
        if not fp.exists():
            tmp=cache/(fp.name+f'.{os.getpid()}.{name}')
            tmp.write_bytes(b)
            os.replace(tmp,fp)
        return b
    cache.mkdir(exist_ok=True,parents=True,mode=0o700)
    with ThreadPoolExecutor(4) as ex:
        blobs=dict(zip(names,ex.map(get,names)))
    return g['meta'],blobs,sha(enc({k:g['objects'][k]['sha256'] for k in names}))

def edges(b):
    im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
    insist(im is not None and im.shape[:2]==(900,1600),'im decode')
    y,x=np.where(original.camera_edges(im)[1])
    return np.column_stack((x,y))
def rawframe(raw):
    jpg,pc,K,packet,transform=raw
    T=transform(packet)
    xyz,ids,_=original.extract_corners(np.frombuffer(pc,dtype=np.float32).reshape(-1,5))
    return xyz,T,K,edges(jpg),ids
def motion(folder):
    p=folder/'motion.py'
    insist(sha(p.read_bytes())==MOTION,'registered motion module')
    spec=importlib.util.spec_from_file_location('motion',p)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.transform
def restore(meta,blobs,transform=None):
    i=meta['i']
    insist(i in TRACKS and len(meta['tokens'])==len(set(meta['tokens']))==N,'input coverage')
    geo=json.loads(gzip.decompress(blobs['geometry']))['records']
    ts=[];truth=[];frames=[];raw=[]
    for j,token in enumerate(meta['tokens']):
        insist(geo[j]['sample_token']==token,'token')
        g=geo[j]['states'][meta['camera']]
        ts.append(g['camera_timestamp'])
        T=np.asarray(g['perturbed_camera2lidar'],float)
        q=np.asarray(g['injected_Q'],float)
        for m in (T[:3,:3],q):
            insist(np.allclose(m.T@m,np.eye(3),rtol=0,atol=1e-7) and abs(np.linalg.det(m)-1)<1e-7,'SO3')
        truth.append(R.from_matrix(q).inv().as_rotvec())
        K=np.asarray(meta['K'][j],float)
        with np.load(io.BytesIO(blobs[f'x{j}']),allow_pickle=False) as z:
            insist(z['conditions'].tolist()==[meta['condition']],'input condition')
            pts,ids,edge=z['xyz'],z['feature_id'],z['image_edge_xy']
        jpg=blobs[f'im{j}']
        xy=edges(jpg)
        insist(len(np.unique(ids))==len(pts)==len(ids) and
            np.array_equal(xy,edge[np.lexsort((edge[:,0],edge[:,1]))]),'point/edge mismatch')
        if transform is not None:
            z=meta['packets'][j]
            insist(i in CLOCK_TRACKS and z['token']==token and z['time']==ts[-1] and z['lidar']==g['timestamp'],'packet identity')
            inp=(jpg,blobs[f'pc{j}'],K,z['motion'],transform)
            xx,TT,_,yy,_=rawframe(inp)
            np.testing.assert_allclose(TT,T,atol=1e-7,rtol=0)
            np.testing.assert_allclose(xx,pts,atol=1e-7,rtol=0)
            insist(np.array_equal(yy,xy),'raw edges')
            raw.append(inp)
        frames.append(Frame(pts,T,K,xy,ids))
    insist(np.allclose(truth,truth[0],atol=1e-9,rtol=0) and min(np.diff(ts))>0,'time or reference drift')
    return frames,raw,R.from_rotvec(truth[0]),(np.array(ts)-ts[0])*1e-6
