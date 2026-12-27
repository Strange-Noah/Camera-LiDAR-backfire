"""Transport for a single approved scene. Worker only sees the projected public input schema."""
from io import BytesIO
import hashlib, json, gzip, tarfile
import numpy as np
from PIL import Image
from online13 import Frame,CHANNELS
from scene import replay

def digest(x):return hashlib.sha256(x).hexdigest()
def enc(x):
    def cast(y):
        if isinstance(y,np.ndarray):return y.tolist()
        if isinstance(y,np.generic):return y.item()
        raise TypeError(type(y))
    return json.dumps(x,default=cast,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def pack_input(job,packets):
    """Trusted producer. packets yields (sample, raw scan bytes, camera dict, seeds).
    Camera values are (camera_us, lidar_us, K, motion, original jpeg, image_size).
    """
    buf=BytesIO()
    with tarfile.open(mode='w',fileobj=buf) as out:
        def add(name,b):
            info=tarfile.TarInfo(name)
            info.size=len(b)
            out.addfile(info,BytesIO(b))
        fields=('id','camera','arm','crop','start','seed_key')
        add('tasks',enc([{k:v[k] for k in fields} for v in job]))
        for i,(token,xyz,cams,seeds) in enumerate(packets):
            if set(cams)!=set(CHANNELS):raise ValueError('incomplete camera row')
            public={}
            for c in CHANNELS:
                tc,tl,K,M,raw,shape=cams[c]
                public[c]=[tc,tl,K,M,shape]
                add(f'{i}/{c}',raw)
            if len({v[1] for v in public.values()})!=1:raise ValueError('LiDAR clock')
            add(f'{i}/lidar',xyz)
            add(f'{i}/meta',enc([token,public,seeds]))
    return buf.getvalue()
def unpack(tar,n):
    def one(k):return tar.extractfile(k).read()
    job=json.loads(one('tasks'))
    for r in job:r['start']=np.asarray(r['start'],dtype=np.float64)
    expected={r['seed_key'] for r in job}
    def stream():
        seen=set()
        for i in range(n):
            token,info,seeds=json.loads(one(f'{i}/meta'))
            if token in seen or not expected<=set(seeds):raise ValueError('unlinked frame')
            seen.add(token)
            raw=one(f'{i}/lidar')
            if len(raw)%20 or not raw:raise ValueError('LiDAR file length')
            xyz=np.frombuffer(raw,dtype='<f4').reshape(-1,5)[:,:3].copy()
            frames={}
            for c in CHANNELS:
                tc,tl,k,m,wh=info[c]
                with Image.open(BytesIO(one(f'{i}/{c}'))) as img:
                    img.load()
                    if img.size!=tuple(wh):raise ValueError('camera shape')
                    rgb=img.convert('RGB')
                frames[c]=Frame(token,c,tl,tc,xyz,rgb,np.asarray(k),np.asarray(m),0,0)
            yield frames,seeds
    return job,stream()
def run_packet(backend,blob,expected_digest,n,batch=96,done=()):
    if digest(blob)!=expected_digest or n<=0:raise ValueError('input')
    stream=BytesIO()
    with tarfile.open(fileobj=BytesIO(blob),mode='r:') as tar:
        members=[x.name for x in tar.getmembers()]
        if len(members)!=len(set(members)) or len(members)!=1+n*8:raise ValueError('member count')
        job,iterator=unpack(tar,n)
        prior=set(done)
        if not prior<={r['id'] for r in job}:raise ValueError('unrecognized prior receipt')
        active=[r for r in job if r['id'] not in prior]
        if not active:return None,{}
        receipt={r['id']:hashlib.sha256() for r in active}
        counts={k:0 for k in receipt}
        with gzip.GzipFile(fileobj=stream,mode='wb',mtime=0,compresslevel=1) as f:
            def sink(i,records,timing):
                f.write(enc({'i':i,'timing':timing})+b'\n')
                for key,r in records:
                    if r['status']=='INVALID_UPDATE':
                        # Preserve invalid IEEE-754 bits without emitting non-standard JSON numbers.
                        bits=[[np.asarray(a,dtype='<f8').tobytes().hex() for a in t] for t in r['steps']]
                        r=dict(r,steps=[],invalid_step_bits=bits)
                    line=enc([key,r])+b'\n'
                    f.write(line)
                    receipt[key].update(line)
                    counts[key]+=1
            replay(backend,active,iterator,sink,batch)
        if set(counts.values())!={n}:raise ValueError('incomplete scene')
    payload=stream.getvalue()
    return payload,dict(input_sha256=expected_digest,output_sha256=digest(payload),bytes=len(payload),frames=n,
                        trajectories={k:h.hexdigest() for k,h in receipt.items()})
def commit(payload,receipt,upload,readback):
    """Object-specific closures supplied by trusted controller. Store receipt only after readback."""
    if payload is None or digest(payload)!=receipt['output_sha256']:raise ValueError('payload')
    upload('output',payload)
    if digest(readback('output'))!=receipt['output_sha256']:raise IOError('output readback')
    r=enc(receipt)
    upload('receipt',r)
    if readback('receipt')!=r:raise IOError('receipt readback')
    return digest(r)
