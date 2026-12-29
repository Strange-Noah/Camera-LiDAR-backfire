"""No network, no sensors. Check disjoint CPU lookahead and pre-freeze isolation."""
from ahead_d28a import listing,ready,room,p
from prepare_v import CAM
pop={str(i):dict(split='fit' if i<18 else 'extension',frames=40) for i in range(138)}
inputs={s:dict(tasks={}) for s in pop}
for u,(s,c,j,n) in p.matrix(pop).items():inputs[s]['tasks'][u]=CAM.index(c)
routes={'%02d'%(i+1):dict(ids=list(pop)[i::10]) for i in range(10)}
m=dict(order=list(pop)[2:],batch=66)
a,b=p.graph(dict(inputs=inputs,routes=routes),m)
seq=listing(a,b,list(pop))
tags=list(seq)
assert room('job',1,{'job','next'},{'next'})==2 and room('job',0,{},set())==4
for k,t in enumerate(tags):
    for frozen in (True,False):
        claimed=set(tags[k+2:k+5])
        r=list(ready(seq,t+'-r1',claimed,{},frozen))
        assert all(seq[j][0]!='run' for j in r)
        choices=list(ready(seq,t,claimed,a,frozen))
        assert choices==[j for j in tags[k+1:] if j not in claimed and (frozen or seq[j][0]!='score')]
print('SIMULATED ONLY. Disjoint lookahead at 420 owner positions, capacity and scoring isolation OK.')

# Exercise the actual lookahead loop against a simulated owner. The two paths
# interleave, including a restart while the owner is still working.
import ahead_d28a as h
import os
from contextlib import ExitStack
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
def cooperation():
    for i,(s,row) in enumerate(inputs.items()):
        row.update(index=i,anchors={'sha256':'a'*64},truth={'sha256':'b'*64})
    for v in routes.values():v['sha256']='c'*64
    meta=dict(inputs=inputs,population=pop,routes=routes)
    m['task_hash']='f'*64
    activity={};archive={};claimed=set();verified=set()
    accepted=[];seen_ids=set();peak=[0];n=[0];head=[tags[0]]
    def start(tag):
        assert tag not in claimed
        claimed.add(tag);activity[tag]=n[0]+1+tags.index(tag)%4
    def reserve(tag,job,seconds,execute):
        assert h.g.prefix==h.g.ref(tag) and len(activity)<(4 if n[0]<12 else 5)
        assert tags.index(tag)>len(accepted) and head[0] in activity
        assert job['mode']==seq[tag][0]
        if job['mode']=='run':
            assert 'truth' not in job and b[tag][1] in verified
            ids=[t['uid'] for t in job['tasks']]
            assert ids==b[tag][2] and not seen_ids.intersection(ids)
            seen_ids.update(ids)
        if job['mode']=='score':assert len(accepted)>=282
        start(tag)
        peak[0]=max(peak[0],len(activity))
    def observe(tag,scope):
        if tag in activity:return None
        assert tag in verified
        if scope=='archive':
            return dict(scenes={s:[dict(frames=40,blob={'sha256':'e'*64})]*7 for s in a[tag]})
        return {}
    class SimulatedRestart(Exception):pass
    def tick(_):
        n[0]+=1
        assert n[0]<1200
        for t in list(activity):
            if activity[t]<=n[0]:verified.add(t);del activity[t]
        while head[0] in verified:
            accepted.append(head[0])
            head[0]=tags[len(accepted)] if len(accepted)<len(tags) else None
        if head[0] and head[0] not in claimed:start(head[0])
        if n[0]==9:raise SimulatedRestart()
    def slot():return int(n[0]<12),set(activity)
    def read(k):
        assert k==h.ROOT+'predictions.json' and len(accepted)>=282
        return h.enc({u:dict(key='mock/'+u,sha256=u) for u in p.matrix(pop)})
    start(head[0])
    with ExitStack() as stack:
        for mod,items in [
          (p,dict(prepare=lambda:(meta,m,{},list(pop)),slots=slot,Pump=lambda:SimpleNamespace(claimed=claimed.copy()))),
          (h,dict(owner=lambda:head[0],observe=observe)),
          (h.time,dict(sleep=tick)),
          (h.f,dict(immutable=lambda k,v:None,parts=lambda:{k:dict(parts=[],sha256=k) for k in routes})),
          (h.g,dict(submit=reserve,s=SimpleNamespace(list_objects_v2=lambda **kw:dict(KeyCount=0)),B='mock',
             sign=lambda k,*args,**kw:[k,kw.get('sha',''),''],get=read,terminal=lambda t:'RUNNING'))]:
            for k,v in items.items():stack.enter_context(patch.object(mod,k,v,create=True))
        stack.enter_context(patch.dict(os.environ,OCAMO_AHEAD='1'*40,OCAMO_AHEAD_SHA=h.digest(Path(h.__file__).read_bytes())))
        try:h.serve()
        except SimulatedRestart:h.serve()
        while head[0]:tick(1)
    assert peak[0]==5 and accepted==tags and len(claimed)==420 and len(seen_ids)>5000
    print('SIMULATED ONLY. Owner coexistence, 420 tasks, no duplicate submits. Lookahead predictions',len(seen_ids))
cooperation()
