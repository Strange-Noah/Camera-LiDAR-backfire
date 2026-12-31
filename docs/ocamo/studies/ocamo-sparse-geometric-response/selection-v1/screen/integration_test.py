"""End-to-end fixed task through a synthetic cache. No network or controller access."""
import io,time,gzip,json,tempfile,os,sys,subprocess
from pathlib import Path
from plan import *
from readback import read,summarize
from worker import pin
from stage import grant
from tests import cal_data
from data import edges,fetch
from geometry import cv2,np,R
class Stub:
    def generate_presigned_url(self,*a,**kwargs):
        return 'local-fixture-no-network'
def mock(i):
    gen=np.random.default_rng(811)
    img=np.zeros((900,1600,3),np.uint8)
    for j in range(25):
        x,y=gen.integers(40,1490),gen.integers(345,810)
        img[y:y+60,x:x+65]=255
    jpg=cv2.imencode('.jpg',img)[1].tobytes()
    xy=edges(jpg)
    K=np.array([[880.,0,800],[0,880,450],[0,0,1.]])
    px=xy[gen.choice(len(xy),32,replace=False)]
    q=R.from_rotvec([1.5,-.8,.5],degrees=True)
    pts=q.apply((np.c_[px,np.ones(len(px))]@np.linalg.inv(K).T)*12)
    buf=io.BytesIO()
    np.savez(buf,xyz=pts,feature_id=np.arange(len(pts)),conditions=['fixture'],image_edge_xy=xy)
    tr=dict(partition='train',tokens=list(range(N)),condition='fixture',camera='mock')
    a=dict(track=tr,i=i,K=[K.tolist()]*N)
    rows=[dict(sample_token=j,states=dict(mock=dict(camera_timestamp=j*500000,
        injected_Q=q.inv().as_matrix().tolist(),perturbed_camera2lidar=np.eye(4).tolist()))) for j in range(N)]
    data=dict(geometry=gzip.compress(enc(dict(records=rows))))
    for j in range(N):
        data['x'+str(j)]=buf.getvalue()
        data['im'+str(j)]=jpg
    refs={k:dict(key='test',bytes=len(b),sha256=sha(b)) for k,b in data.items()}
    registration=dict(config=dict(inner=list(TRACKS),test_locked=True),inputs={str(i):[a,refs]},
                      scenes=dict(inner={str(i):0}))
    return registration,data
def test():
    cpu=min(os.sched_getaffinity(0))
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        i=72
        reg,b=mock(i)
        end=int(time.time())+300
        g=grant(Stub(),reg,i,end)
        for blob in b.values():
            (d/sha(blob)).write_bytes(blob)
        (d/'72.json').write_bytes(enc(g))
        idx=enc({'72':sha(enc(g))})
        (d/'index.json').write_bytes(idx)
        c=cal_data()
        c['directions']=c['directions'].tolist()
        del c['vectors']
        (d/'c').write_bytes(enc(c))
        cmd=[sys.executable,str(ROOT/'worker.py'),'fixed-72-0','--cpu',str(cpu),'--stop-at',str(end),
             '--grants',str(d),'--cache',str(d),'--out',str(d/'results'),'--index',sha(idx),'--cal',str(d/'c'),'--cal-sha',sha(enc(c))]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=270,env=dict(os.environ,SCREEN_SOLVER='one'))
        if p.returncode:
            raise RuntimeError(p.stderr[-1300:])
        stats=summarize(d/'results',sha(enc(c)))
        n=len(stats['private_static'])
        assert n==40 and len(stats['missing'])==37 and len(stats['private_event_rows'])==16
        insist(len(stats['files'])==1,'duplicate')
        print(json.dumps(dict(scope='synthetic cache only',frames=n,actual_arms=16,
            full_event_worker=True,readback=True,unrun_tasks=37),indent=2))
if __name__=='__main__':
    test()
