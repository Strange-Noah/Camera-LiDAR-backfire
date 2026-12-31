"""CPU test of the real packing, cropping, state propagation and scorer, using a fake predictor."""
import sys, tempfile, shutil, io, hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.extend([str(here.parent),str(here.parents[1]/'PF-v1.3')])
import numpy as np
from PIL import Image
from transport import enc, pack_input
from pf_basis import run,rotation,CHANNELS,YAW
from score_basis import grade,summary

class Dummy:
    def run(self,image,xyz,K,x,lock,seed):
        out=[]
        for i in range(3):
            d=rotation(.002)
            if not lock:d[:3,3]=[.0001,.0002,.0003]
            x=d@x
            out.append((np.zeros(6),d,x))
        return out

def scene(root,j):
    buf=io.BytesIO()
    Image.new('RGB',(80,40)).save(buf,format='JPEG')
    rng=np.random.default_rng(396+j)
    xyz=rng.normal(size=(320,5)).astype('<f4')
    xyz[:,:3]*=6
    K=[[40.,0.,40.],[0.,40.,20.],[0.,0.,1.]]
    jobs=[];gt={};seeds={}
    for h in range(2):
        for n,c in enumerate(CHANNELS):
            g=np.eye(4)
            g[:3,:3]=np.array([[1,0,0],[0,0,-1],[0,1,0]])@rotation(YAW[c])[:3,:3]
            g[:3,3]=[.25,-.1,.4]
            key=f'{n}-{h}'
            seeds[key]=[n+1,h+1]
            for a in ('3D','6D'):
                for crop in ('initial','current'):
                    k=hashlib.sha256(str((j,len(jobs))).encode()).hexdigest()
                    jobs.append(dict(id=k,camera=c,arm=a,crop=crop,start=rotation(3.)@g,seed_key=key))
                    gt[k]=dict(true=g,cohort='T565',camera=c,arm=a,crop=crop)
    packets=((str(i),xyz.tobytes(),{c:(i+10,i+9,K,np.eye(4),buf.getvalue(),[80,40])
                                     for c in CHANNELS},seeds) for i in range(40))
    (root/f'input{j}').write_bytes(pack_input(jobs,packets))
    (root/f'score{j}').write_bytes(enc(gt))

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for j in range(2):scene(root,j)
        run(root,Dummy())
        shutil.copy(root/'original.gz',root/'archived.gz')
        records=grade(root)
        s=summary(records)
        assert s['front_control_max_deg'] < 1e-8
        assert s['max_camera_error_m'] < 5e-5
        assert max(abs(q['original']['last']-q['virtual']['last']) for q in records)<1e-8
        assert all(abs(q['original']['last']-3.24)<1e-7 for q in records)
        assert len(enc(records)) and len(enc(s))
        print('SYNTHETIC ONLY: 2 x 48 x 40 full tracker and 16 probe checks passed',s['max_camera_error_m'])
