"""Synthetic-only occupancy, dependency and restart regression for the d28a overlay."""
import os
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import ExitStack
import parallel_d28a as p
from cloudio import digest,enc
from panel import matrix
from prepare_v import CAM

def trial():
    population={str(i):dict(split='fit' if i<18 else 'extension',frames=40) for i in range(138)}
    inputs={s:dict(index=int(s),tasks={},anchors=dict(sha256='a'*64),truth=dict(sha256='b'*64)) for s in population}
    plan=matrix(population)
    for uid,(s,cam,j,k) in plan.items():inputs[s]['tasks'][uid]=CAM.index(cam)
    routes={'%02d'%(k+1):dict(ids=[str(i) for i in range(k,138,10)],sha256='0'*64) for k in range(10)}
    meta=dict(population=population,inputs=inputs,routes=routes)
    m=dict(batch=66,order=list(population)[2:])
    cache={u:dict(key='cached/'+u,sha256=u) for u in plan if plan[u][0] in ('0','1')}
    a,b=p.graph(meta,m)
    records={};inflight={};files={};started=set(cache);scored=set()
    capacity=[1];peak=[0];scans=[0]
    def slots():
        scans[0]+=1
        return capacity[0],set(inflight)
    def submit(tag,job,seconds,execute):
        assert tag not in records and tag not in inflight and execute and p.g.prefix==p.g.ref(tag)
        assert len(inflight)+capacity[0]<5
        if tag in a:
            assert sorted(job['keep'])==a[tag] and job['archive']==tag[7:9]
            out=dict(scenes={s:[dict(frames=40,blob=dict(sha256='c'*64)) for _ in range(7)] for s in a[tag]})
        else:
            ids=[t['uid'] for t in job['tasks']]
            if tag in b:
                assert b[tag][1] in records and ids==b[tag][2] and 'truth' not in job
                assert not started.intersection(ids)
                started.update(ids)
                out=dict(proof={u:u for u in ids})
            else:
                assert p.g.ref(p.PLAN)+'predictions.json' in files and started==set(plan)
                assert job['mode']=='score' and not scored.intersection(ids)
                scored.update(ids);out=dict(results=[dict(uid=u,sha256=u) for u in ids])
        inflight[tag]=out
        peak[0]=max(peak[0],len(inflight))
    def inspect(tag,retire):
        if tag in inflight:return False
        assert tag in records
        return True
    class Restart(Exception):pass
    def pause(obj):
        assert inflight
        capacity[0]=0
        for k in sorted(inflight,reverse=True)[:2]:records[k]=inflight.pop(k)
        if len(records)==2:raise Restart()
        obj.next_scan=0
    def pages(**kw):
        return [{'CommonPrefixes':[dict(Prefix=p.g.ref(t)) for t in set(inflight)|set(records)]}]
    server=SimpleNamespace(get_paginator=lambda x:SimpleNamespace(paginate=pages),list_objects_v2=lambda **kw:dict(KeyCount=0))
    with ExitStack() as e:
        for n,v in dict(B='mock',s=server,accepted=records.__getitem__,inspect=inspect,submit=submit,
            sign=lambda k,*args,**kw:[k,kw.get('sha',''),''],exists=lambda k:k in files or k.endswith('/spec.json'),
            get=files.__getitem__,put=files.__setitem__).items():
            e.enter_context(patch.object(p.g,n,v,create=True))
        e.enter_context(patch.object(p.f,'parts',lambda:{k:dict(parts=[],sha256=k) for k in routes}))
        e.enter_context(patch.object(p,'slots',slots))
        e.enter_context(patch.object(p.Pump,'pause',pause))
        for attempt in range(3):
            pump=p.Pump()
            e.enter_context(patch.object(p.f,'step',pump.step))
            try:p.drive(pump,meta,m,cache.copy(),list(population))
            except Restart:
                assert attempt==0 and peak[0]==4 and len(inflight)==2
                capacity[0]=1
                continue
            assert attempt>0 and not inflight and len(records)==420 and len(files)==138
            assert started==set(plan)==scored and peak[0]==5
        print('SIMULATION ONLY: 4 -> 5 slots, live restart, 420 batches, 10872 unique IDs, second traversal OK')
if __name__=='__main__':trial()

