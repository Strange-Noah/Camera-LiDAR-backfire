"""Trusted side. Reads only approved metadata, never expose GT to a tracker."""
from hashlib import sha256
from pathlib import Path
from io import BytesIO
import numpy as np
from PIL import Image
from pf_adapter import CHANNELS,Frame,apply,inv,motion,paired_seed,validate

def rigid(record):
    from scipy.spatial.transform import Rotation
    w,x,y,z=record['rotation']
    if abs(np.linalg.norm([x,y,z,w])-1)>1e-5:raise ValueError('quaternion')
    T=np.eye(4)
    T[:3,:3]=Rotation.from_quat([x,y,z,w]).as_matrix()
    T[:3,3]=record['translation']
    if not validate(T):raise ValueError('pose')
    return T

def allocation(approved_m_names):
    if len(set(approved_m_names))!=len(approved_m_names):raise ValueError('duplicates')
    return {name:i for i,name in enumerate(sorted(approved_m_names,
            key=lambda s:(sha256(('PF-v1.1|'+s).encode()).hexdigest(),s)))}

def perturbation(group,scene,camera,sigma,seed,matrices,ranks):
    if group not in ('T115','V35','M135','V35-M') or camera not in CHANNELS:raise ValueError('group')
    if sigma==0 and seed==0:return np.eye(3),'clean'
    if not (sigma in range(1,6) and seed in range(5)):raise ValueError('condition')
    name=f'sigma{sigma}_seed{seed}'
    donor=CHANNELS[(ranks[scene]+5*(sigma-1)+seed)%6] if group in ('M135','V35-M') else camera
    Q=np.array(matrices[name][donor],dtype=np.float64)
    if Q.shape!=(3,3) or not np.allclose(Q.T@Q,np.eye(3),rtol=0,atol=1e-9) or np.linalg.det(Q)<0:
        raise ValueError('rotation')
    return Q,name

def initial(A,B,Q):
    D=np.eye(4)
    D[:3,:3]=Q
    return inv(D)@inv(B)@A

def packet(scene,sample,camera,condition,sd_l,sd_c,ego_l,ego_c,A,K,jpeg,scan):
    if sd_l['sample_token']!=sample or sd_c['sample_token']!=sample or camera not in CHANNELS:
        raise ValueError('sample')
    for sd,g in [(sd_l,ego_l),(sd_c,ego_c)]:
        if not sd['is_key_frame'] or sd['ego_pose_token']!=g['token']:
            raise ValueError('misassociated pose or sweep')
        if sd['timestamp']!=g['timestamp']:raise ValueError('timestamp mismatch')
    if len(scan)%20 or not len(scan):raise ValueError('scan length')
    xyz=np.frombuffer(scan,dtype='<f4').reshape(-1,5)[:,:3].copy()
    with Image.open(BytesIO(jpeg)) as img:
        img.load()
        if img.size!=(sd_c['width'],sd_c['height']):raise ValueError('image shape')
        rgb=img.convert('RGB')
    args=scene,camera,sample,condition
    return Frame(sample,camera,sd_l['timestamp'],sd_c['timestamp'],xyz,rgb,K,
                 motion(A,rigid(ego_l),rigid(ego_c)),paired_seed(*args,'crop'),paired_seed(*args,'model'))

def check_projection(A,B,GL,GC,Q,points,K):
    X=inv(B)@A
    M=motion(A,GL,GC)
    direct=inv(B)@inv(GC)@GL@A
    H=inv(direct)
    D=np.eye(4)
    D[:3,:3]=Q
    assert np.max(abs(X@M-direct))<=1e-8
    assert np.max(abs(inv(M)@inv(initial(A,B,Q))-H@D))<=1e-8
    p=apply(X,apply(M,points))
    q=apply(inv(B),apply(inv(GC),apply(GL,apply(A,points))))
    good=(p[:,2]>1)&(q[:,2]>1)
    if not good.any():return 0
    def project(x):
        u=x[good]@K.T
        return u[:,:2]/u[:,2,None]
    assert np.max(abs(project(p)-project(q)))<=1e-4
    return int(good.sum())
