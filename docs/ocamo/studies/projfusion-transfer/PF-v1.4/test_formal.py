"""No Test assets. Small in-memory controller and a pair of uneven synthetic scenes."""
import io,json
from pathlib import Path
import numpy as np
from PIL import Image
from formal import authorize,segment,schedule,score_closed
from transport import digest,pack_input
from synthetic import Fake,rigid
from design import tasks
from layout import task_names,allocate,CAM
from trusted import seed_table

def test():
    try:authorize({},None,None,None)
    except PermissionError:pass
    else:raise AssertionError('unsigned release')
    records=[dict(rank=i,frames=40+(i<8),sha256=digest(str(i).encode())) for i in range(150)]
    assert len(schedule(records,{}))==75
    receipt0=dict(input_sha256=records[0]['sha256'],frames=41,trajectories=dict.fromkeys(range(264)))
    remaining=schedule(records,{0:receipt0})
    assert len(remaining)==75 and len(remaining[-1])==1 and sum(map(len,remaining))==149
    try:schedule(records,{8:receipt0})
    except ValueError:pass
    else:raise AssertionError('conflicting receipt')
    grid={k:{c:rigid(.03,[0,0,0])[:3,:3] for c in CAM} for k in task_names()[:-1]}
    inputs={};truth={};packets=[];store={}
    for j,n in enumerate([5,6]):
        name='fixture'+str(n)
        plan=allocate({name:dict(cohort='T565',frames=n)})[name]
        jobs,score=tasks(name,plan,grid,np.eye(4),{c:np.eye(4) for c in CAM},'fixture')
        def stream():
            for i in range(n):
                b=io.BytesIO()
                Image.new('RGB',(224,112),(i,24,81)).save(b,format='JPEG')
                cams={c:(2000*i+1,2000*i+5,[[120,0,112],[0,120,56],[0,0,1]],np.eye(4),b.getvalue(),(224,112)) for c in CAM}
                xyz=np.array([[0,0,4 if i else -4,1,0],[.3,.2,8 if i else -3,1,0]],dtype='<f4').tobytes()
                yield str(i),xyz,cams,seed_table(name,str(i),score)
        inputs[j]=pack_input(jobs,stream())
        truth[j]=score
        packets.append(dict(rank=j,frames=n,bytes=len(inputs[j]),sha256=digest(inputs[j])))
    def remote(i):
        db=store.setdefault(i,{})
        return db.__setitem__,db.__getitem__
    stats,accepted=segment(Fake(),packets,inputs.__getitem__,remote,lambda x:None)
    assert set(accepted)=={0,1} and stats['rows']==2904 and stats['no_points']==528
    for i,r in enumerate(packets):
        data=store[i];receipt=json.loads(data['receipt'])
        assert accepted[i]==digest(data['receipt'])
        out=score_closed(data['output'],receipt,truth[i],[str(j) for j in range(r['frames'])])
        assert len(out)==264 and all(t['score']['valid_total']==r['frames']-1 for t in out)
    print('PASS closed replay, signed-release rejection, 75 segments, 528 scored synthetic tracks, 2904 updates, 528 empty frames')
if __name__=='__main__':test()
