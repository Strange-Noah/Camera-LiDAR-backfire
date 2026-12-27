from transport import *
from synthetic import Fake,rigid
from layout import allocate,task_names
from trusted import build,seed_table
from scoring import score_track
def run():
    p=allocate({'s':dict(cohort='TEST150',frames=6)})['s']
    g={k:{c:rigid(.1,[0,0,0])[:3,:3] for c in CHANNELS} for k in task_names()[:-1]}
    jobs,evals=build('s',p,'test',g,np.eye(4),{c:np.eye(4) for c in CHANNELS},'fixture',{'s'})
    jobs=jobs[:24]
    tok=[str(i) for i in range(6)]
    def packets():
        for i,t in enumerate(tok):
            b=BytesIO()
            Image.new('RGB',(224,112),(i,24,81)).save(b,format='JPEG')
            cams={c:(2000*i+1,2000*i+5,[[120,0,112],[0,120,56],[0,0,1]],np.eye(4),b.getvalue(),(224,112)) for c in CHANNELS}
            xyz=np.array([[0,0,4,1,0],[.3,.2,8,1,0]],dtype='<f4').tobytes()
            yield t,xyz,cams,seed_table('s',t,{j['id']:evals[j['id']] for j in jobs})
    x=pack_input(jobs,packets())
    y,r=run_packet(Fake(),x,digest(x),len(tok))
    store={}
    stamp=commit(y,r,store.__setitem__,store.__getitem__)
    assert len(stamp)==64 and len(r['trajectories'])==24
    key=jobs[0]['id']
    lines=[json.loads(l) for l in gzip.decompress(y).splitlines()]
    rows=[l[1] for l in lines if type(l)==list and l[0]==key]
    assert score_track(rows,evals[key]['true'],tok)['valid_total']==6
    assert run_packet(Fake(),x,digest(x),len(tok),done=r['trajectories'])==(None,{})
    _,rr=run_packet(Fake(),x,digest(x),len(tok),done=[key])
    assert len(rr['trajectories'])==23 and key not in rr['trajectories']
    try:commit(y,r,store.__setitem__,lambda _:b'corrupt')
    except IOError:pass
    else:raise AssertionError('readback missed corruption')
    return dict(transport='synthetic in-memory',frames=len(tok),rows=144,all_accepted_skip=True,
                one_accepted_skip=True,corruption_rejected=True)
if __name__=='__main__':print(run())
