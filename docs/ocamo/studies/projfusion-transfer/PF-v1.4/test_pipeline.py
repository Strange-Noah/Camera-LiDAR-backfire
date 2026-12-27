from design import tasks
from synthetic import Fake,rigid
from layout import allocate,task_names,CAM
from trusted import seed_table
from pipeline import replay_many
from transport import pack_input
import tempfile,io,gzip,json,numpy as np
from PIL import Image
from pathlib import Path
def test():
    grid={k:{c:rigid(.02,[0,0,0])[:3,:3] for c in CAM} for k in task_names()[:-1]}
    with tempfile.TemporaryDirectory() as td:
        dest=Path(td)
        inputs=[]
        for n in (2,3):
            name='mock'+str(n)
            plan=allocate({name:dict(cohort='T565',frames=n)})[name]
            jobs,score=tasks(name,plan,grid,np.eye(4),{c:np.eye(4) for c in CAM},'fixture')
            def frames():
                for i in range(n):
                    b=io.BytesIO()
                    Image.new('RGB',(224,112),(i,24,81)).save(b,format='JPEG')
                    cams={c:(2000*i+1,2000*i+5,[[120,0,112],[0,120,56],[0,0,1]],np.eye(4),b.getvalue(),(224,112)) for c in CAM}
                    xyz=np.array([[0,0,4,1,0],[.3,.2,8,1,0]],dtype='<f4').tobytes()
                    if i==2:
                        xyz=np.array([[0,0,-4,1,0]],dtype='<f4').tobytes()
                    yield str(i),xyz,cams,seed_table(name,str(i),score)
            p=dest/name
            p.write_bytes(pack_input(jobs,frames()))
            inputs.append((p,n))
        stats,receipts=replay_many(Fake(),inputs,dest,lambda p:None)
        assert stats['rows']==1320 and stats['valid']==1056 and stats['no_points']==264 and stats['center_drift_m']<1e-6
        for j,r in enumerate(receipts):
            data=gzip.decompress((dest/('rows%d.gz'%j)).read_bytes())
            assert len([x for x in data.splitlines() if x[:1]==b'[' and x[2:66].decode() in r['trajectories']])==r['frames']*264
        print('PASS',stats)
if __name__=='__main__':test()
