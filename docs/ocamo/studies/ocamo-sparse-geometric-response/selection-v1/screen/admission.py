"""Run after synthetic checks, inside the sole authorized Pod. Input-only grants."""
import argparse,json,os,subprocess,sys,time,tempfile
from plan import *
from worker import pin,ticks,delta
def child(a):
    pin(a.cpu)
    from data import fetch,restore
    from geometry import np,D,R,search,dist
    from oracle_screen import fit,old
    from threadpoolctl import threadpool_limits
    args=json.loads(a.settings.read_bytes())
    def tick():
        insist(time.time()<args['stop_at'],'expired')
    meta,b,stamp=fetch(Path(args['grants']),args['index'],72,Path(args['cache']),False,tick)
    frames,_,G,_=restore(meta,b)
    f=frames[0];ix=np.arange(len(f.ids))
    # Pilot directions for solver parity only. Deliberately excluded from experiment results.
    cal=dict(vectors=old.directions(),s_a=[1]*3,s_c=[1]*3)
    z={}
    with threadpool_limits(1):
        a.ready.touch()
        while not a.start.exists():
            tick()
            time.sleep(.02)
        first=ticks()
        start=time.perf_counter()
        for j in range(2):
            tick()
            r,w,*_=fit(f,G,ix,cal,True)
            insist(set(w)=={'strict','relaxed'},'check archived first frame')
            z['strict'+str(j)]=w['strict']
            z['relaxed'+str(j)]=w['relaxed']
            trace,_=search(f,R.identity(),ix,w['strict'])
            z['trace'+str(j)]=np.array([list(q.as_rotvec())+[v] for q,v in trace])
            z['scores'+str(j)]=frames[j].matrix(D[:56])
        wall=time.perf_counter()-start
        thread=delta(first,ticks())
    np.savez(a.result,**z)
    print(json.dumps(dict(seconds=wall,threads=thread,input_sha=stamp)))
def bench(settings):
    import numpy as np
    cpus=sorted(os.sched_getaffinity(0))[:2]
    out={}
    with tempfile.TemporaryDirectory() as folder:
        d=Path(folder)
        for group,labels in enumerate([['old'],['one']]+([['p1','p2']] if len(cpus)==2 else [])):
            start=d/('run%d'%group)
            children={}
            try:
                for k,key in enumerate(labels):
                    children[key]=subprocess.Popen([sys.executable,str(ROOT/'admission.py'),str(settings),
                        '--cpu',str(cpus[k]),'--ready',str(d/key),'--start',str(start),
                        '--result',str(d/(key+'.npz'))],stdout=subprocess.PIPE,text=True,
                        env=dict(os.environ,SCREEN_SOLVER='original' if key=='old' else 'one'))
                until=min(time.time()+180,json.loads(settings.read_bytes())['stop_at'])
                while not all((d/key).exists() for key in labels):
                    insist(time.time()<until and all(p.poll() is None for p in children.values()),'admission startup')
                    time.sleep(.1)
                start.touch()
                for key,p in children.items():
                    s,_=p.communicate(timeout=max(1,until-time.time()))
                    insist(p.returncode==0,'admission failure')
                    out[key]=json.loads(s)
                    insist(out[key]['input_sha']==out['old']['input_sha'],'changed input')
                    with np.load(d/'old.npz') as ref,np.load(d/(key+'.npz')) as x:
                        insist(ref.files==x.files,'keys')
                        for name in ref.files:
                            np.testing.assert_allclose(x[name],ref[name],atol=1e-9,rtol=1e-8)
            finally:
                for p in children.values():
                    if p.poll() is None:
                        p.kill();p.wait()
    speed=(2*out['one']['seconds']/max(out['p1']['seconds'],out['p2']['seconds'])) if 'p1' in out else None
    return dict(trials=out,speed=speed,cpus=cpus,parity=True,
                settings_sha=sha(settings.read_bytes()),jobs=2 if speed is not None and speed>1 else 1)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('settings',type=Path)
    p.add_argument('--cpu',type=int)
    for k in ('start','ready','result'):
        p.add_argument('--'+k,type=Path)
    args=p.parse_args()
    if args.cpu is not None:
        child(args)
    else:
        print(json.dumps(bench(args.settings)))
