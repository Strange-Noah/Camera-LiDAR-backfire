"""Synthetic protocol checks. Pinned real pilot never mixed with fixtures."""
import tempfile,sys,time,gzip,io,json
from plan import *
from worker import save,pin
from readback import read,summarize
import os
if hasattr(os,'sched_getaffinity'):
    pin(min(os.sched_getaffinity(0)))
from geometry import *
from closed import closed,rollout,initial,judge,lsclock
from data import validate_cal,restore,rawframe,load_grant
from static_eval import run_static
from oracle_screen import old
import pilot_review
from threadpoolctl import threadpool_limits

def fake():
    K=np.array([[880.,0,800],[0,880,450],[0,0,1.]])
    G=R.from_rotvec([1.5,-.8,.5],degrees=True)
    frames=[]
    gen=np.random.default_rng(132)
    for i in range(6):
        n=72
        uv=gen.uniform([190,325],[1460,835],(n,2))
        pts=G.apply((np.c_[uv,np.ones(n)]@np.linalg.inv(K).T)*gen.uniform(3,50,(n,1)))
        xy=np.unique(np.round((uv[:,None]+np.c_[np.arange(-5,6),np.zeros(11)]).reshape(-1,2)),axis=0)
        frames.append(Frame(pts,np.eye(4),K,xy,np.arange(n)))
    return frames,G
def cal_data():
    return validate_cal(dict(directions=old.directions()[:13]/old.RAD[0],
               source_sha256='0'*64,s_a=[1.,2.,3.],s_c=[4.,5.,6.]))
def reject(fn):
    try:
        fn()
    except (ValueError,FileExistsError):
        return
    raise RuntimeError('expected rejection')
def pilot_rows():
    rows=[]
    for j,(name,_,pair) in enumerate(old.centers(R.identity(),R.identity())):
        v=dict(accepted=True,held_pairs=64,held_positive_pairs=34,r_prim=0.,violation=0.,
            G_minus_Z=-1. if j else 0.,gamma_qp=.1,min_sides=[-1.,1.,2.],min_curve=2.,
            max_abs_slope=1.,rms_uniform=.25,rms_to_G=.13 if j else 0.,
            selected_error_deg=.1+j*.01,selected_h=j)
        arms={'strict':v}
        if pair:
            arms['relaxed']={**v,'selected_error_deg':.2+j*.002}
        rows.append(dict(center=name,variants=arms,status='lp_ok',gamma_lp=.1,curve_scale=1.,
                         equal_G_minus_Z=1. if j else 0.,equal_two_sided=.5))
    return dict(competitor=True,rows=rows)
def restore_test():
    img=np.zeros((900,1600,3),np.uint8);img[355:670,400:1440]=255
    jpg=cv2.imencode('.jpg',img)[1].tobytes()
    from data import edges
    xy=edges(jpg)
    raw=np.zeros((32*150,5),np.float32)
    r=np.random.default_rng(143)
    raw[:,:3]=r.uniform([-3,-2,4],[4,3,22],(len(raw),3))
    raw[:,3]=r.uniform(0,250,len(raw))
    raw[:,4]=np.arange(len(raw))%32
    pts,ids,_=original.extract_corners(raw)
    insist(len(pts)>10,'fixture')
    K=[[880.,0,800],[0,880,450],[0,0,1.]]
    meta=dict(i=72,tokens=list(range(N)),camera='X',condition='A',K=[K]*N,
              packets=[dict(token=j,time=j*500000,lidar=j,motion={}) for j in range(N)])
    records=[dict(sample_token=j,states=dict(X=dict(perturbed_camera2lidar=np.eye(4).tolist(),
                  injected_Q=np.eye(3).tolist(),camera_timestamp=j*500000,timestamp=j))) for j in range(N)]
    buf=io.BytesIO()
    np.savez(buf,xyz=pts,feature_id=ids,conditions=['A'],image_edge_xy=xy)
    blobs={'geometry':gzip.compress(enc(dict(records=records)))}
    for j in range(N):
        blobs.update({f'im{j}':jpg,f'pc{j}':raw.tobytes(),f'x{j}':buf.getvalue()})
    f,rows,G,times=restore(meta,blobs,lambda m:np.eye(4))
    reject(lambda:restore(meta|dict(i=0),blobs))
    reject(lambda:restore(meta|dict(tokens=meta['tokens'][::-1]),blobs))
    insist(len(f)==len(rows)==40 and times[-1]==19.5,'raw parity')
    a=rollout(rows[:1],G,'all',[[123]],True,lambda:None)
    insist(len(a)==1 and (a[0]['available'] or 0)<=BUDGET,'clock path')
def main():
    assert lsclock.tests() and len(tasks())==len(set(t['id'] for t in tasks()))==38
    assert all(sum(events(i)[1][-2:]==a for i in TRACKS)==2 for a in AXES)
    check=pilot_review.analyze(pilot_rows())
    assert check['strict_by_center']['5']['sign_counts']['1e-06']['gt_to_center']==6
    assert check['paired_shift_relaxed_minus_strict']['error_cost']['median']<0
    reject(lambda:pilot_review.analyze(dict(competitor=False,rows=[])))
    reject(lambda:validate_cal(dict(directions=np.ones((13,3)))))
    f,G=fake()
    times=np.arange(40)*.5
    for e in events(72)[1:]:
        assert abs(dist(initial(G,e),G)-float(e[:-2]))<1e-8
    tick=lambda:None
    st=run_static(f,R.identity(),G,72,0,cal_data(),tick,anchor=5)
    assert st['D']==728 and st['H']==722
    z=st['records'][-1]
    assert z['history_n']==5 and len(z['paired']['rows'])==9
    assert len(z['study'])==30 and len(z['deciles'])==12
    assert all(len(a['cross'])==4 for a in z['study'][0]['variants'].values())
    assert 'strict' in z['study'][0]['variants']
    short=run_static(f[:2],R.identity(),R.identity(),72,0,None,tick)
    for j,a in enumerate(short['records']):
        for k in a['methods']:
            u,b=a['methods'][k],st['records'][j]['methods'][k]
            assert (u is b is None) or u['winner']==b['winner']
    trials=closed((f*7)[:40],R.identity(),G,times,72,0,tick)
    assert set(trials)==set(ARMS)
    for arm,r in trials.items():
        assert len(r['trace'])==40 and max(a['calls'] for a in r['trace'])<=12
    assert trials['past_direct']['trace'][0]['history']==0
    assert trials['past_direct']['trace'][5]['history']==5
    assert trials['mean']['trace'][5]['history']==4
    changed=rollout(f[:1],R.identity(),'past_direct',[[1]],False,tick)
    assert changed[0]['pose']==trials['past_direct']['trace'][0]['pose']
    empty=[dict(pose=[0.,0.,0.],kind='NO_RESULT',done=.2,available=None) for j in range(N)]
    judge0=judge(empty,R.identity(),G,times,True)
    assert judge0['fresh']==0 and not judge0['stable'] and judge0['over']==N
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'result.gz'
        payload={'static':st,'loops':trials}
        h=save(path,payload)
        assert h==sha(path.read_bytes())
        reject(lambda:save(path,payload))
        reject(lambda:pilot_review.read(path))
        # Exercise the independent summary with an expanded test fixture only.
        task=tasks()[2]
        proto=dict(task=task,scene=0,engine=ENGINE,registration=REG,cal_sha='fixture',solver='one',
             schedule=sha(enc(make())),input_sha='fixture',wall_s=1,rss_kib=1,loops=trials)
        records=[]
        for n in range(40):
            src=z if n==ANCHOR else st['records'][min(n,4)]
            records.append(dict(src,frame=n))
        proto['static']={**st,'records':records}
        fp=Path(d)/(task['id']+'.json.gz')
        save(fp,proto)
        reject(lambda:read(fp,task,'wrong'))
        summary=summarize(Path(d),'fixture')
        assert len(summary['missing'])==37 and len(summary['private_event_rows'])==16
        assert summary['anchors']['1B.lp_ok']>0 and len(enc(summary))>0
    restore_test()
    print(json.dumps(dict(scope='synthetic only',matrix='passed',pilot_reader_fixture=True,
        fixed_methods=len(trials),closed_frames=16*40,static_frames=len(f),full_size_banks=[728,722],
        checked_centers=len(z['study']),additional_controls=len(z['paired']['rows']),
        changed_labels_same_choices=True,raw_clock_fixture=True,readback_coverage=True,checks='passed'),indent=2))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    with threadpool_limits(1):
        main()
