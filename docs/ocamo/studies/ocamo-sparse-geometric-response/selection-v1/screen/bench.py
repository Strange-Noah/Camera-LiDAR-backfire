"""Deterministic local CPU parity test in fresh processes. No real input."""
import os,sys,json,time,subprocess,tempfile
from pathlib import Path
from worker import pin,ticks,delta
from plan import insist,ROOT
def trial(cpu,save):
    pin(cpu)
    import numpy as np
    from oracle_screen import old,Frame,R,probes,fit,search
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        gen=np.random.default_rng(132)
        px=gen.uniform([180,340],[1420,840],(112,2))
        K=np.array([[880.,0,800],[0,880,450],[0,0,1.]])
        G=R.from_rotvec([1.5,-.8,.5],degrees=True)
        pts=G.apply((np.c_[px,np.ones(len(px))]@np.linalg.inv(K).T)*gen.uniform(3,50,(len(px),1)))
        xy=np.unique(np.round((px[:,None]+np.c_[np.arange(-5,6),np.zeros(11)]).reshape(-1,2)),axis=0)
        ix=np.arange(len(px));f=Frame(pts,np.eye(4),K,xy,ix)
        cal=dict(vectors=old.directions(),s_a=[1]*3,s_c=[1]*3)
        start=ticks();t=time.perf_counter()
        ws=[];ss=[]
        for j in range(4):
            r,w,*_=fit(f,G,ix,cal,True)
            insist(set(w)=={'strict','relaxed'},'solver parity cases')
            ws.extend([w['strict'],w['relaxed']])
            tr,_=search(f,R.identity(),ix,w['strict'])
            ss.extend([v for _,v in tr])
        wall=time.perf_counter()-t
        np.savez(save,w=np.array(ws),trace=np.array(ss))
        print(json.dumps(dict(threads=delta(start,ticks()),seconds=wall)))
def launch(folder,name,cpu,mode):
    env=dict(os.environ,SCREEN_SOLVER=mode)
    return subprocess.Popen([sys.executable,str(ROOT/'bench.py'),str(cpu),str(folder/name)],
         stdout=subprocess.PIPE,text=True,env=env)
def collect(p):
    st,_=p.communicate(timeout=100)
    insist(p.returncode==0,'child exit')
    x=json.loads(st)
    x['threads'].pop('cpu_ticks')
    return x
def main():
    import numpy as np
    cpus=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else [0]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);out={}
        for tag in ['original','one']:
            out[tag]=collect(launch(d,tag,cpus[0],tag))
        if len(cpus)>1:
            jobs={k:launch(d,k,c,'one') for c,k in zip(cpus,['parallel1','parallel2'])}
            for tag,p in jobs.items():
                out[tag]=collect(p)
        ref=np.load(d/'original.npz')
        for tag in out:
            z=np.load(d/(tag+'.npz'))
            for var in ['w','trace']:
                np.testing.assert_allclose(z[var],ref[var],rtol=1e-8,atol=1e-9)
        if 'parallel2' in out:
            out['synthetic_throughput_ratio']=2*out['one']['seconds']/max(out[k]['seconds'] for k in ['parallel1','parallel2'])
        out['scope']='four synthetic LPs, eight QPs and four fixed searches per process'
        out['parity']='passed'
        print(json.dumps(out,indent=2))
if __name__=='__main__':
    if len(sys.argv)>1:
        trial(int(sys.argv[1]),sys.argv[2])
    else:
        main()
