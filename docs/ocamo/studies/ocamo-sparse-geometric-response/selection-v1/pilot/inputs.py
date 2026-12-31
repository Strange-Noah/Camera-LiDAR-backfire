"""Small read-only R2 host grant, plus restricted worker loader. No provision API."""
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import urllib.request

REG = '6ea8cb8933a1ae7985036c8e6bfa8f61c36c856dc9f32d74b783fee9b3c00e31'
ROOT = 'projects/ocamo/sparse-geometric-response/'
BUCKET = 'ocamo-research'
N = 6
TRACK = 72
NEEDED = ['geometry'] + [p+str(i) for i in range(N) for p in ('x','im')]

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha(x):
    return hashlib.sha256(x).hexdigest()

def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',',':')).encode()

def grant(client, registration, cutoff):
    require(len(registration) == 4023369 and sha(registration) == REG, 'unexpected registration')
    reg = json.loads(registration)
    require(TRACK in reg['config']['inner'] and reg['config']['test_locked'], 'population')
    a, refs = reg['inputs'][str(TRACK)]
    tr = a['track']
    require(tr['partition'] == 'train' and int(a['i']) == TRACK and len(set(tr['tokens'])) == 40, 'track')
    meta = dict(partition='train', i=TRACK, tokens=tr['tokens'][:N], K=a['K'][:N],
                condition=tr['condition'], camera=tr['camera'])
    objects = {}
    ttl = int(cutoff - time.time())
    require(60 <= ttl <= 1800, 'grant lifetime')
    for name in NEEDED:
        ref = refs[name]
        length = ref['bytes']
        require(length > 0 and len(ref['sha256']) == 64, 'object identity')
        headers = {}
        if 'offset' in ref:
            start = ref['offset']
            headers['Range'] = f'bytes={start}-{start+length-1}'
        url = client.generate_presigned_url('get_object',
            Params=dict(Bucket=BUCKET, Key=ref['key'], **headers), ExpiresIn=ttl)
        objects[name] = dict(url=url, headers=headers, size=length, sha256=ref['sha256'])
    return dict(reg=REG, meta=meta, objects=objects, expires=cutoff)

def issue(dest, cutoff):
    import boto3
    from botocore.config import Config
    client = boto3.Session(profile_name='r2-ocamo').client(
        's3', region_name='auto', endpoint_url=os.environ['OCAMO_ENDPOINT'],
        config=Config(signature_version='s3v4', retries={'total_max_attempts':3}))
    key = ROOT+'ABC-v1.1/REGISTRATION_'+REG[:12]+'.json'
    with client.get_object(Bucket=BUCKET, Key=key)['Body'] as f:
        registration = f.read(4023370)
    payload = encode(grant(client, registration, cutoff))
    with os.fdopen(os.open(dest, os.O_CREAT|os.O_EXCL|os.O_WRONLY, 0o600), 'wb') as f:
        f.write(payload)
    # No URL, private token, key or credential in stdout.
    print(sha(payload))

def download(path, expected):
    raw = Path(path).read_bytes()
    require(sha(raw) == expected, 'grant digest')
    g = json.loads(raw)
    require(g['reg']==REG and set(g['objects']) == set(NEEDED), 'unexpected scope')
    require(g['meta']['i']==TRACK and g['meta']['partition']=='train', 'inner only')
    blobs = {}
    for name in NEEDED:
        ref = g['objects'][name]
        require(time.time() < g['expires'] and ref['url'].startswith('https://'), 'expired grant or URL')
        try:
            req = urllib.request.Request(ref['url'], headers=ref['headers'])
            with urllib.request.urlopen(req, timeout=30) as f:
                if 'Range' in ref['headers']:
                    require(f.status==206, 'range ignored')
                b = f.read(ref['size']+1)
        except Exception:
            raise RuntimeError('restricted GET failed for '+name) from None
        require(len(b)==ref['size'] and sha(b)==ref['sha256'], 'bad object '+name)
        blobs[name] = b
    return restore(g['meta'], blobs)

def restore(meta, blobs):
    import cv2
    import numpy as np
    from scipy.spatial.transform import Rotation
    from original import camera_edges
    require(meta['partition']=='train' and meta['i']==TRACK and len(set(meta['tokens']))==N, 'split')
    records = json.loads(gzip.decompress(blobs['geometry']))['records']
    frames, refs, times = [], [], []
    for i, tok in enumerate(meta['tokens']):
        require(records[i]['sample_token']==tok, 'token mismatch')
        g = records[i]['states'][meta['camera']]
        T = np.asarray(g['perturbed_camera2lidar'], dtype=float)
        q = np.asarray(g['injected_Q'],dtype=float)
        for rot in (q, T[:3,:3]):
            require(np.allclose(rot.T@rot,np.eye(3),atol=1e-7,rtol=0)
                    and abs(np.linalg.det(rot)-1)<1e-7,'rotation')
        times.append(g['camera_timestamp'])
        refs.append(Rotation.from_matrix(q).inv().as_rotvec())
        with np.load(io.BytesIO(blobs['x'+str(i)]), allow_pickle=False) as z:
            require(z['conditions'].tolist()==[meta['condition']], 'condition')
            pts, ids, xy = z['xyz'], z['feature_id'], z['image_edge_xy']
        img = cv2.imdecode(np.frombuffer(blobs['im'+str(i)],np.uint8),cv2.IMREAD_COLOR)
        require(img is not None and img.shape[:2]==(900,1600), 'image size')
        y, x = np.where(camera_edges(img)[1])
        edge = np.column_stack((x,y))
        require(np.array_equal(edge,xy[np.lexsort((xy[:,0],xy[:,1]))]), 'Canny parity')
        require(len(np.unique(ids))==len(pts)==len(ids) and len(edge)>=10,'point/edge identity')
        frames.append((pts,T,np.asarray(meta['K'][i],float),edge,ids))
    require(np.allclose(refs,refs[0],atol=1e-9,rtol=0) and min(np.diff(times))>0, 'clock/GT')
    return frames, Rotation.from_rotvec(refs[0])

if __name__=='__main__':
    if len(sys.argv)!=3:
        raise SystemExit('inputs.py NEW_PRIVATE_GRANT_PATH ABSOLUTE_EXPIRY_UNIX')
    issue(sys.argv[1],int(sys.argv[2]))
