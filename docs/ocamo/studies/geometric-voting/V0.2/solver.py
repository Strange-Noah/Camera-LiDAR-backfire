"""Streaming, blind eight-arm solver. The label is only used by a separate scorer."""
from time import perf_counter
from collections import deque
import numpy as np
from bench import encode,decode,subset
from propose import hypotheses
from engine import obs,publish,tally_rule
from cloudio import ensure,digest
from queries import weak,combine
from supplement import Frame
from fusion import measure,matches,rank,polish,score

ARMS='RABWNUCG'
def legacy(window):
    W=[f.old for f in window];U,k,local,cross=hypotheses(W)
    tables=[obs(w,U) for w in W]
    r,info=tally_rule(W,U,tables,1,.20,{})
    return dict(choice=r,**info),dict(pool=U,k=k,local=local,cross=cross,tables=tables,source=subset(W[-1]))

def step(w,prev):
    start=perf_counter()
    r,old=legacy(w)
    mid=perf_counter()
    T,k,local,cross=hypotheses([f.line for f in w])
    ext=dict(pool=T,source=subset(w[-1].line),k=k,local=local,cross=cross)
    weakU,grid=weak(w)
    U,pools,axis=combine(old['pool'],T,weakU)
    prop=perf_counter()
    raw=[measure(f,U) for f in w]
    meas=perf_counter()
    # All alternatives are recoverable by indexing the compact edge tensors in raw.
    # Shared U/C/G correspondence membership is calculated once.
    states={'R':r};traces={}
    for name,arms,ids in [('lines','A',pools['A']),('weak','W',pools['W']),('all','BNUCG',np.arange(len(U)))]:
        pairs=[matches(f,x,len(U),name) for f,x in zip(w,raw)]
        table={};saved=[]
        for h in ids:
            modes=['C','U'] if name=='all' and h<len(pools['C']) else ['C']
            table[h]=z=score(w,U[h],[a[h] for a in pairs],modes)
            b=z['C']
            saved.append(np.column_stack([b['frame'],b['edges'][:,2:5],b['c'],b['w'],z['U']['w'] if 'U' in z else np.zeros(len(b['w']))]))
        traces[name]=dict(index=ids,ptr=np.r_[0,np.cumsum(list(map(len,saved)))],chosen=np.concatenate(saved))
        for arm in arms:
            ix=pools[arm];mode='U' if arm=='U' else 'C'
            stats=[table[h][mode] for h in ix]
            decision=rank(arm,U[ix],stats);decision['choice']=None
            j=decision['leader'];h=ix[j]
            if decision['reason']=='ok':
                decision['choice'],decision['refine']=polish(w,U[h],stats[j],arm,name)
            states[arm]=decision
    publish(states,prev)
    f=w[-1]
    log=dict(t=f.t,states=states,old=old,expanded=ext,grid=grid,weak=weakU,axis=axis,U=U,pools=pools,
             raw=raw,traces=traces,source=f.raw,slots=f.slots,reserved=f.hold)
    return log,np.diff([start,mid,prop,meas,perf_counter()])

def episode(laser,images,anchor,observation_id):
    ensure(len(laser)==len(images)==len(anchor['packet']) and set(anchor)=={'X','packet'},'blind')
    prev={a:np.eye(3) for a in ARMS};window=deque(maxlen=5)
    for i,(l,p,(K,M,ct,lt)) in enumerate(zip(laser,images,anchor['packet'])):
        begin=perf_counter()
        f=Frame(i,l,p,K,np.asarray(M),np.asarray(anchor['X']),observation_id)
        window.append(f);stage=perf_counter()
        z,timing=step(list(window),prev)
        if i==0:z['anchor']=anchor
        yield z,np.r_[stage-begin,timing]

def audit(records,expected):
    prev={a:np.eye(3) for a in ARMS};total=0
    for j,z in enumerate(records):
        ensure(j==z['t'] and set(z['states'])==set(prev),'coverage')
        ensure(len(z['raw'])==min(j+1,5),'causality')
        pools=z['pools']
        ensure(np.array_equal(pools['U'],pools['C']) and np.array_equal(pools['C'],pools['G']),'shared pool')
        ensure(len(pools['N'])==len(pools['C']),'control size')
        for a in prev:
            x=z['states'][a];q=x['output']
            ensure(np.allclose(q@q.T,np.eye(3),atol=1e-9,rtol=0) and abs(np.linalg.det(q)-1)<1e-9,'rotation')
            ensure(np.array_equal(prev[a],x['previous']),'time')
            ensure((x['choice'] is None)==(x['reason']!='ok'),'gate')
            ensure(np.array_equal(q,prev[a] if x['choice'] is None else x['choice']),'publish')
            prev[a]=q;total+=1
        ensure(np.array_equal(z['states']['C']['table'],z['states']['G']['table']),'evidence')
    ensure(total==expected*len(ARMS),'states')
    return total
