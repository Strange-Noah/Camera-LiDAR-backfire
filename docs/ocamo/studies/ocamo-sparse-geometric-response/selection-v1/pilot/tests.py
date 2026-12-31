"""Offline synthetic unit and failure-path checks. Never uses remote credentials."""
import gzip,io,json,shutil,sys,tempfile,time
from pathlib import Path
import numpy as np
from run import (R,N,original,cv2,experiment,synthetic,Frame,inspect_frame,
                 move,threadpool_limits,err,require,encode)
from inputs import restore,download,REG,NEEDED,sha
from diagnostic import solve
from readback import verify
from check_design import check_design

def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise RuntimeError('expected a rejection')

def fixture():
    img=np.zeros((900,1600,3),np.uint8)
    img[400:710,600:1050]=210
    b=cv2.imencode('.jpg',img)[1].tobytes()
    im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
    y,x=np.where(original.camera_edges(im)[1])
    f=io.BytesIO()
    np.savez(f,feature_id=np.arange(2),xyz=[[1.,2.,6.],[1.,1.,3.]],conditions=['A'],
             image_edge_xy=np.column_stack([x,y]))
    meta=dict(i=72,tokens=list(range(N)),camera='cam',condition='A',partition='train',
              K=[[[800,0,800],[0,800,450],[0,0,1]]]*N)
    records=[dict(sample_token=i,states=dict(cam=dict(perturbed_camera2lidar=np.eye(4).tolist(),
             injected_Q=np.eye(3).tolist(),camera_timestamp=10+i))) for i in range(N)]
    bmap={'geometry':gzip.compress(encode(dict(records=records)))}
    bmap.update({'im'+str(i):b for i in range(N)})
    bmap.update({'x'+str(i):f.getvalue() for i in range(N)})
    return meta,bmap

def tests(result):
    a=verify(result,'synthetic')
    reject(lambda:verify(result,'train_inner_72_first_six'))
    meta,blobs=fixture()
    ff,G=restore(meta,blobs)
    require(len(ff)==N and G.magnitude()==0,'restore')
    reject(lambda:restore(meta|dict(tokens=meta['tokens'][::-1]),blobs))
    reject(lambda:restore(meta|dict(partition='validation'),blobs))
    with tempfile.TemporaryDirectory() as tmp:
        copy=Path(tmp)/'trial'
        shutil.copytree(result,copy)
        (copy/'blind0.json').write_bytes(b'{}')
        reject(lambda:verify(copy,'synthetic'))
        p=Path(tmp)/'expired'
        raw=encode(dict(reg=REG,meta=meta,objects={n:{} for n in NEEDED},expires=time.time()-60))
        p.write_bytes(raw)
        reject(lambda:download(p,sha(raw)))
        reject(lambda:download(p,'bad'))
    e=np.ones((39,8))
    rec,w=solve(e,np.zeros_like(e))
    require(set(w)=={'strict','relaxed'},'positive control')
    for v in w.values():
        np.testing.assert_allclose(v,1,rtol=1e-6)
    rec,w=solve(-e,np.zeros_like(e))
    require(rec['status']=='lp_2' and not w,'infeasible control')
    # Stop at the next frame, check exactly the first blind record has been emitted.
    frames,truth=synthetic()
    def run_until_first(fs,g):
        out=[]
        def tick():
            if out:
                raise TimeoutError()
        try:
            experiment(fs,g,tick,lambda kind,obj:out.append((kind,obj)))
        except TimeoutError:
            pass
        require(len(out)==1 and out[0][0]=='blind','checkpoint')
        rec=out[0][1]
        rec.pop('static_s')
        rec.pop('bank_s')
        for d in rec['closed'].values():
            d.pop('kernel_s')
        return rec
    base=run_until_first(frames,truth)
    varied=run_until_first([frames[0]]+list(reversed(frames[1:])),R.identity())
    require(base==varied and not base['prior_available'],'blind and causal start')
    print(json.dumps(dict(checks='passed',fake_restore=True,order_rejected=True,
        population_rejected=True,bad_digest_rejected=True,expired_grant_rejected=True,
        tamper_rejected=True,positive_and_infeasible=True,first_checkpoint_preserved=True,
        hidden_truth_and_future_frames_changed=True,integrity=a['integrity'])))

if __name__=='__main__':
    with threadpool_limits(1):
        tests(Path(sys.argv[1]))
