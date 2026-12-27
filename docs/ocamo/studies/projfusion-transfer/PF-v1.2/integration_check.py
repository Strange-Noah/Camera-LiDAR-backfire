"""Two synthetic frames through the full adapter and frozen network."""
from pf_adapter import Tracker,advance,Frame,CHANNELS,inv,paired_seed
from pf_backend import load_frozen
from batch import Batched
from PIL import Image
import numpy as np, json
from time import perf_counter

def run_test():
    network=Batched(load_frozen())
    gen=np.random.default_rng(992)
    tracks=[]
    items=[]
    for cond in range(4):
        for c,key in enumerate(CHANNELS):
            X=np.eye(4)
            X[:3,3]=[.1*cond,.2,.1]
            for a,b in [('6D','current'),('6D','initial'),('3D','current'),('3D','initial')]:
                tracks.append(Tracker(network,key,X,a,b))
                items.append((cond,c,key))
    out=[]
    copies=[Tracker(network,t.camera,t.initial,t.arm,t.crop) for t in tracks[:6]]
    for n in range(2):
        rgbs=[Image.fromarray(gen.integers(0,256,(224,448,3),dtype=np.uint8)) for _ in CHANNELS]
        xyz=gen.uniform([-19,-5,3],[19,5,42],(16384,3))
        frames=[]
        for cond,c,key in items:
            K=np.array([[360-8*c,0,225],[0,312+2*c,110],[0,0,1.]])
            M=np.eye(4)
            M[0,3]=-.1*n+.03*c
            seeds=[paired_seed('synthetic',key,str(n),str(cond),purpose) for purpose in ('crop','model')]
            frames.append(Frame(str(n),key,1000000+n*500000,999999+n*500000+c,xyz,rgbs[c],K,M,*seeds))
        t=perf_counter()
        bundle=advance(tracks,frames)
        took=perf_counter()-t
        assert all(x['status']=='OK' for x in bundle)
        for j in range(0,len(tracks),4):
            assert bundle[j+1]['sample_hash']==bundle[j+3]['sample_hash']
            if n==0:
                assert len(set(row['sample_hash'] for row in bundle[j:j+4]))==1
                assert max(np.max(abs(bundle[j+k]['after']-bundle[j+k+1]['after'])) for k in (0,2))<=1e-5
        same=[]
        for t,f,row in zip(copies,frames,bundle):
            reference=t.update(f)
            same.append([reference['sample_hash']==row['sample_hash'],float(np.max(abs(reference['after']-row['after'])))])
        out.append(dict(duration_s=took,rows=len(tracks),valid=len(bundle),reference=same,
                        max_drift_m=float(max(np.linalg.norm(inv(t.X)[:3,3]-inv(t.initial)[:3,3]) for t in tracks if t.arm=='3D'))))
    return dict(synthetic=True,keys=426,frames=out,rows_match=all(ok and err<=1e-5 for x in out for ok,err in x['reference']))
if __name__=='__main__':print(json.dumps(run_test()))
