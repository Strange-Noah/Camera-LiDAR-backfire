"""Synthetic exercise only. No real observations, weights or GPU."""
import numpy as np
from PIL import Image
from collections import defaultdict
from scipy.spatial.transform import Rotation
from pf_adapter import Tracker as Reference,Frame,CHANNELS
from online13 import Tracker
from scene import replay
from trusted import build,seed_table
from layout import allocate,summary,CAM,task_names
from scoring import score_track
def rigid(angle,x):
    t=np.eye(4)
    t[:3,:3]=Rotation.from_rotvec([0,angle,0]).as_matrix()
    t[:3,3]=x
    return t
class Fake:
    def run(self,image,xyz,K,X,lock,seed):
        out=[]
        for _ in range(3):
            v=1.e-5*(float(np.mean(xyz[:,0]))+float(image.mean())+1)
            d=rigid(v,[0 if lock else 0.0002,0,0])
            X=d@X
            out.append((np.array([0,v,0,2e-4,0,0]),d,X))
        return out
    def run_many(self,items):return [self.run(*it) for it in items]
def run():
    assert tuple(CAM)==tuple(CHANNELS)
    rng=np.random.default_rng(1803)
    names=task_names()[:-1]
    q={n:{c:rigid(.03+.0002*i+.001*j,[0,0,0])[:3,:3].tolist() for j,c in enumerate(CAM)}
        for i,n in enumerate(names)}
    plan=allocate({'alpha':{'cohort':'TEST150','frames':41}})
    cfg=plan['alpha']
    A=np.eye(4)
    B={cam:rigid(0,[.01*c,.2,.04]) for c,cam in enumerate(CAM)}
    try:build('alpha',cfg,'test',q,A,B,'unit',set())
    except ValueError:pass
    else:raise AssertionError('positive filter')
    jobs,truth=build('alpha',cfg,'test',q,A,B,'unit',{'alpha'})
    assert len(jobs)==624 and len(truth)==624
    jobs=jobs[:24]
    fake=Fake()
    refs=[Reference(fake,j['camera'],j['start'],j['arm'],j['crop']) for j in jobs]
    traces=defaultdict(list)
    cached={}
    tokens=[]
    def stream():
        for i in range(41):
            sample='sample-%d'%i
            tokens.append(sample)
            cloud=rng.uniform([-8,-4,2],[8,4,20],(563,3))
            if i==3:cloud[:,2]*=-1
            seeds=seed_table('alpha',sample,{j['id']:truth[j['id']] for j in jobs})
            group={}
            for c,cam in enumerate(CAM):
                dt=-25*c
                img=Image.fromarray(rng.integers(0,256,(96,192,3),dtype=np.uint8))
                K=np.array([[124.,0,96],[0,127.,48],[0,0,1]])
                group[cam]=Frame(sample,cam,100000+i*500000,100000+i*500000+dt,cloud,img,K,
                               rigid(.00001*i,[.0001*c,0,0]),0,0)
            for r,j in zip(refs,jobs):
                f=group[j['camera']]
                a,b=seeds[j['seed_key']]
                cached[j['id']]=r.update(Frame(**dict(vars(f),crop_seed=a,model_seed=b)))
            yield group,seeds
    def sink(i,rows,timing):
        for key,row in rows:
            ref=cached[key]
            assert row['sample_hash']==ref['sample_hash'] and np.array_equal(row['after'],ref['after'])
            assert (row['status']=='NO_POINTS')==(i==3)
            traces[key].append(row)
    replay(fake,jobs,stream(),sink,17)
    for k,t in traces.items():
        r=score_track(t,truth[k]['true'],tokens)
        assert r['valid_total']==40 and not r['stable']
        assert (r['max_cm']<1e-4)==(truth[k]['arm']=='3D')
    try:score_track(t[:-1],truth[k]['true'],tokens)
    except ValueError:pass
    else:raise AssertionError('missing frame accepted')
    return dict(n_frames=41,all_four_arms=True,views=6,reference_rows=24*41,matched_rows=sum(map(len,traces.values())),trajectories=24,
        admission_rejection=True,missing_frame_rejection=True,no_points_rollback=True,source='synthetic mock backend')
if __name__=='__main__':print(run())
