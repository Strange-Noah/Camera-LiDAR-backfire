"""Read-only second-session checks on anonymous R2 ledgers.
No perturbation labels or clean poses. Writes only verification/diagnostic outputs.
"""
import numpy as np
from bench import *
from engine import labels
from collections import defaultdict
def counter(w,U,tables,states):
    v2=states['V2'];v3=states['V3'];n=len(U)
    selected=np.zeros(n,dtype='i8')
    channels=np.zeros((3,6),dtype='i8')
    total=np.zeros(7,dtype='i8')
    supporters=defaultdict(set); seen=set()
    for f,(st,s,e) in zip(w,tables):
        good=(e[:,3].astype('i4')&1)>0
        total += [len(st)*f.S,(st[:,:,0]==-1).sum(),(st[:,:,0]==-2).sum(),
                 (st[:,:,0]==0).sum(),(st[:,:,0]>0).sum(),good.sum(),len(e)-good.sum()]
        # Independent census for every candidate, including non-winners.
        a=e[good,:4].astype('i4');h,i,j,bits=a.T
        ensure(np.array_equal(np.bincount(h*f.S+i,minlength=n*f.S),np.maximum(st[:,:,0],0).ravel()),'edge counts')
        grp=(bits&4)>0;raw=(bits&2)>0
        names=f.src[i]*2+f.tgt[j]
        for q,mask in enumerate([np.ones(len(i),bool),raw,grp]):
            channels[q]+=np.bincount(names[mask],minlength=6)
        for q,mask in enumerate([raw,grp,(bits&8)>0]):
            counts=np.bincount(h[mask],minlength=n)
            ensure(np.array_equal(counts,s[:,q,0]),'membership')
            if q==1:selected+=counts
        for x,g in [(h[grp],f.sg[i[grp]]),(h[grp],f.tg[j[grp]])]:
            ensure(len(set(zip(x,g)))==len(x),'reuse')
        for a0,b0 in zip(h[grp].tolist(),f.sg[i[grp]].tolist()):supporters[a0].add((f.t,b0))
    ensure(np.array_equal(selected,v3['count']),'group counts')
    a=v3['leader'];b=v3['runner']
    left=supporters[a];right=supporters[b];ncur=sum(t==w[-1].t for t,_ in left)
    r=states['V3']['output'];u=states['V3']['previous']
    shapes=[len(np.unique(v3['peaks'])),int(selected[a]),ncur,len(left&right),len(left|right),
            int(len(left)>0 and not ncur),int(v2['leader']!=states['V1G']['leader']),
            int(a!=states['V3-current-pool']['leader']),int(states['V3']['choice'] is not None),int(states['V3']['moved'])]
    ensure(abs(np.linalg.det(r)-1.)<1e-8 and np.linalg.norm(r.T@r-np.eye(3))<1e-8,'SO3')
    return np.r_[total,channels.ravel(),shapes]
def check(args):
    try:
        tick=now()
        b=fetch(args['file']);laser,pic=[front(*x) for x in args['inputs']]
        res=replay(b,laser,pic,True)
        prev=new_state();led=Ledger();counts=[];worst=0.
        for t,row in enumerate(frames(b)):
            if t==0:vs=geometry(laser,pic,row['anchor'])
            w=window(vs,t);led.by.pop(t-5,None)
            U=row['U'];T=[led.access(a,U,g)[1] for a,g in zip(w,row['tallies'])]
            counts.append(counter(w,U,T,row['states']))
            for mode,st in row['states'].items():
                if st['choice'] is None:ensure(np.array_equal(st['output'],prev[mode]),'HOLD')
                ensure(np.array_equal(st['previous'],prev[mode]),'carry')
                prev[mode]=st['output']
        ensure(len(counts)==40,'length')
        return dict(i=args['i'],j=args['j'],proof=digest(b),replay=res,counts=np.array(counts).tolist(),wall=now()-tick)
    except BaseException as ex:
        at='.'.join(str(f.lineno) for f in traceback.extract_tb(ex.__traceback__)[-4:])
        raise ValueError(str(args['j'])+' '+type(ex).__name__+' '+at+' '+str(ex)[:18].replace('/','-')) from None
def execute(job):
    import frontjob
    start=now();qa.main();negative()
    ensure(frontjob.version()==job['versions'],'environment')
    tasks=job['tasks'];result=[]
    ensure(len(set((a['i'],a['j']) for a in tasks))==len(tasks)==168,'exact coverage')
    with ProcessPoolExecutor(3,mp_context=mp.get_context('fork')) as pool:
        work=[pool.submit(check,t) for t in tasks[::-1]]
        for fut in as_completed(work):
            try:result.append(fut.result())
            except BaseException:
                for f in work:f.cancel()
                raise
            if len(result)%8==0 or len(result)==1:
                progress(job,'audit',done=len(result),seconds=now()-start)
    return dict(spec=job['spec'],version=frontjob.version(),reports=result,wall=now()-start,final=system())
