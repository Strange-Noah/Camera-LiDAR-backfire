"""CPU checks with a scripted backend. No nuScenes observation is used."""
import json,io
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from dataclasses import replace
from pf_adapter import advance,Tracker,CHANNELS,inv,apply,select,preprocess
from prepare import allocation,perturbation,initial,packet,check_projection
from stability import summarize

def pose(a,t=(0,0,0)):
    x=np.eye(4);x[:3,:3]=Rotation.from_rotvec(a).as_matrix();x[:3,3]=t
    return x

class Scripted:
    def run(self,image,xyz,K,x0,lock,seed):
        assert image.shape==(3,224,448) and xyz.shape==(8192,3)
        steps=[]
        for _ in range(3):
            v=[0,0,0] if lock else [.04,.03,0]
            D=pose([0,.03,0],v)
            x0=D@x0
            steps.append((np.array([0,.03,0,.04,.03,0]),D,x0))
        return steps

class Invalid(Scripted):
    def run(self,*args):
        steps=super().run(*args)
        steps[1][0][0]=np.nan
        return steps

def test():
    rng=np.random.default_rng(45)
    pc=rng.uniform([-16,-8,4],[16,8,35],(20000,3))
    scan=np.c_[pc,np.zeros((len(pc),2))].astype('<f4').tobytes()
    im=io.BytesIO()
    Image.new('RGB',(1600,900),'blue').save(im,format='JPEG')
    K=np.array([[1200,0,800],[0,1200,450],[0,0,1.]])
    A=pose([.01,.02,.03],[1.2,.01,1.85])
    B=pose([0,.01,.13],[1.4,.3,1.42])
    Q=pose([0,-.07,.02])[:3,:3]
    X=initial(A,B,Q)
    G1=pose([0,0,0],[3.,1,0])
    G2=pose([0,0,0],[3.1,1,0])
    n=check_projection(A,B,G1,G2,Q,pc,K)
    assert n>0
    def packet_at(i,c):
        sample='t'+str(i)
        def records(t,d):
            return (dict(is_key_frame=True,sample_token=sample,ego_pose_token=str(t),timestamp=t,width=1600,height=900),
                    dict(token=str(t),timestamp=t,rotation=[1,0,0,0],translation=[3.+d,1.,0.]))
        l,gl=records(1000000+500000*i,0)
        r,gr=records(1010000+500000*i,.1*(i+1))
        return packet('mock',sample,c,'sigma1_seed0',l,r,gl,gr,A,K,im.getvalue(),scan)
    ranks=allocation(['scene-%d'%i for i in range(135)])
    mats={'sigma1_seed0':{c:pose([i*.01,0,0])[:3,:3] for i,c in enumerate(CHANNELS)}}
    for s in ranks:
        q=[perturbation('M135',s,c,1,0,mats,ranks)[0] for c in CHANNELS]
        assert all(np.array_equal(y,q[0]) for y in q)
    for c in CHANNELS:
        tracks=[Tracker(Scripted(),c,X,a,b) for a in ['3D','6D'] for b in ['current','initial']]
        p0=packet_at(0,c);p1=packet_at(1,c)
        first=[t.update(p0) for t in tracks]
        last=[t.update(p1) for t in tracks]
        assert len({x['sample_hash'] for x in first})==1
        assert last[0]['sample_hash']!=last[1]['sample_hash']
        assert last[1]['sample_hash']==last[3]['sample_hash']
        assert np.allclose(last[1]['screening_X'],X) and np.allclose(last[0]['screening_X'],first[0]['after'])
        assert not np.allclose(last[1]['after'],first[1]['after'])
        assert np.allclose(last[1]['frozen'],first[1]['after'])
        assert not np.allclose(last[1]['frozen_projection'],first[1]['frozen_projection'])
        assert np.linalg.norm(inv(last[0]['after'])[:3,3]-inv(X)[:3,3])<1e-10
        assert np.linalg.norm(inv(last[2]['after'])[:3,3]-inv(X)[:3,3])>.1
        for bad in (p1,replace(p1,sample='bad',camera_us=8888888,camera='other')):
            try:tracks[0].update(bad)
            except ValueError:pass
            else:raise AssertionError('out-of-order or mixed camera')
        fail=Tracker(Invalid(),c,X,'3D','current').update(p0)
        assert fail['status']=='INVALID_UPDATE' and np.array_equal(fail['after'],X)
        empty=Tracker(Scripted(),c,X,'6D','current').update(replace(p0,xyz=np.array([[0,0,-10]])))
        assert empty['status']=='NO_POINTS' and np.array_equal(empty['after'],X)
        _,scaled=preprocess(p0.rgb,K)
        ids,n0=select(np.array([[0.,0,5]]),X,scaled,9)
        assert len(ids)==8192 and n0==1 and np.all(ids==0)
        assert np.allclose(scaled,[[336,0,224],[0,1200*224/900,112],[0,0,1]])
        replay=Tracker(Scripted(),c,X,'3D','current').update(p0)
        assert replay['sample_hash']==first[0]['sample_hash'] and np.array_equal(replay['after'],first[0]['after'])
    class Multi(Scripted):
        def run_many(self,items):return [self.run(*it) for it in items]
    fake=Multi()
    alltracks=[Tracker(fake,c,X,a,b) for c in CHANNELS for a in ('6D','3D') for b in ('initial','current')]
    ff=[packet_at(0,t.camera) for t in alltracks]
    out=advance(alltracks,ff)
    for i,t in enumerate(alltracks):
        expected=Tracker(fake,t.camera,X,t.arm,t.crop).update(ff[i])
        assert np.array_equal(expected['after'],out[i]['after'])
        assert out[i]['backend_batch_size']==24
    shifted=[packet_at(1,t.camera) for t in alltracks]
    shifted[0]=replace(shifted[0],xyz=np.array([[0,0,-10]]))
    try:advance(alltracks,shifted[:-1]+[ff[-1]])
    except ValueError:pass
    else:raise AssertionError('missing rollback')
    assert all(len(t.seen)==1 for t in alltracks)
    assert advance(alltracks,shifted)[0]['status']=='NO_POINTS'
    def rows(values):
        return [(str(i),str(i//2),'sigma1_seed'+str(j),x) for i,x in enumerate(values) for j in range(5)]
    assert summarize(rows([1.]*35))['classification']=='direction_consistent'
    assert summarize(rows([50]+[-1]*34))['classification']=='direction_sensitive'
    assert summarize(rows([1]))['classification']=='insufficient'
    return dict(synthetic=True,cameras=6,variants=4,frames=2,projection_points=n,
                batch=24,matched_assignment=135,stability_tests=3,rollback=True,empty_roi=True)
if __name__=='__main__':print(json.dumps(test()))
