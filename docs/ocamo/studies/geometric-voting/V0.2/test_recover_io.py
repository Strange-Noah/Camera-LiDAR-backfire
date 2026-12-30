"""Offline recovery and negative tests, no cloud access."""
from unittest.mock import patch
from types import SimpleNamespace
import io,contextlib
import recover_io as o,reverse_only as ro,test_resume_five as old
from recover_io import g,v,p,r,digest,enc

def check():
    old.test()
    reject=old.reject
    for mode in ('archive','replay'):
        src=o.package(mode)
        assert all(src[k]==v.speed.worker()[k] for k in ['solver.py','judge.py','arc.cpp','ballot3.py','fusion.py'])
    blobs,src,make=old.sample()
    for u,x in src.items():x["key"]="mock/"+u

    with patch.object(ro,'fetch',lambda ref:blobs[ref[0]]):
        ref=make()['tasks'][0]['blob']
        def test(x):
            return ro.audit_file(x,40,lambda a:[a[:]],lambda a,n:8*n if a==[blobs['0']] else 0)
        assert test(ref)['sha256']==src['0']['sha256']
        reject(lambda:test([ref[0],'0'*64,'pieces']))
        reject(lambda:test([[['0','1'*64,'']],ref[1],'pieces']))
    data=dict(processes=1,reports=[],proof={},binding=o.binding(src),
        reverse={u:x['sha256'] for u,x in src.items()},details=[
        dict(uid=u,states=320,bytes=len(blobs[u]),sha256=src[u]['sha256']) for u in reversed(src)])
    assert o.validate_reverse(src,data)==data['reverse']
    for fault in (dict(binding='invalid'),dict(reverse={}),dict(details=list(reversed(data['details']))),
            dict(details=data['details'][1:]),dict(details=[dict(data['details'][0],states=319)]+data['details'][1:])):
        reject(lambda:o.validate_reverse(src,dict(data,**fault)))
    row=[dict(frames=40,blob=dict(bytes=5,sha256='0'*64)) for _ in range(7)]
    keep=list('abcdefghijkl')
    rec=dict(keep=keep,cached={s:row for s in keep[:4]},history=[],original=digest(enc(src)),
        workers={m:r.gate.fingerprint(o.package(m)) for m in ('replay','archive')})
    def front():
        return dict(mode='archive',keep=keep,dest=dict.fromkeys(keep),journal=dict.fromkeys(keep))
    arc=dict(scenes=dict.fromkeys(keep,row),pipeline=dict(workers=4,channels=84))
    keys={o.ARC,o.v.FIRST,o.v.FIRST+'-r1'};docs={}
    for s in keep:docs[g.ref(o.ARC+'-r1')+'front/'+s+'.json']=enc(row)
    server=SimpleNamespace(get_paginator=lambda s:SimpleNamespace(paginate=lambda **kw:[dict(
        CommonPrefixes=[dict(Prefix=g.ref(t)) for t in keys])]),list_objects_v2=lambda **kw:dict(KeyCount=0))
    owner=SimpleNamespace(owned=True,poll=lambda:True)
    launched=[];responses={};writes={}
    def launch(tag,job,seconds,execute):
        assert execute and tag not in keys and 'truth' not in job
        if tag==o.ARC+'-r1':
            assert list(job['reuse'])==keep[:4] and list(job['dest'])==keep[4:]
            responses[tag]=arc
        else:
            assert tag==o.READ and job['tasks']==[] and job['binding']==o.binding(src) and len(job['reverse'])==56
            responses[tag]=data
        assert r.gate.fingerprint(g.modules())==rec['workers'][job['mode']]
        launched.append(tag);keys.add(tag)
        q=g.ref(tag)
        docs[q+'spec.json']=enc(dict(modules=r.gate.fingerprint(g.modules()),scope=job['mode'],tag=tag,parent=p.BASE,expected='mock'))
        docs[q+'expected.json']=enc(dict(episodes=[],n=job.get('n')))
    with contextlib.ExitStack() as st:
        for name,value in dict(B='test',s=server,exists=docs.__contains__,get=lambda key,*a:docs[key],submit=launch,
                     sign=lambda k,**kw:[k,kw['sha'],''],inspect=lambda t,retire:True,accepted=responses.__getitem__).items():
            st.enter_context(patch.object(g,name,value,create=True))
        st.enter_context(patch.object(o,'RECORD',rec,create=True))
        st.enter_context(patch.object(r,'ORIGINAL',lambda k,b:writes.setdefault(k,b)))
        st.enter_context(patch.object(p,'slots',lambda:(0,set())))
        def init():
            ctl=o.Recovery(owner,r.gate.source());ctl.sources[v.FIRST]=(src,40)
            return ctl
        ctl=init()
        ctl.live=set(range(5))
        for t in (o.ARC,v.FIRST):
            try:ctl.step(t,40500,front)
            except p.Pending:pass
            else:raise AssertionError('ran above capacity')
        assert not launched
        ctl.live.clear()
        for t in (o.ARC,v.FIRST):
            try:ctl.step(t,40500,front)
            except p.Pending:pass
            else:raise AssertionError('missing job')
        for _ in range(2):
            ctl=init()
            assert ctl.step(o.ARC,40500,front)==arc
            assert ctl.step(v.FIRST,40500,front)['proof']==data['reverse']
            assert o.route('a',o.ARC,rec)==o.ARC and o.route('e',o.ARC,rec)==o.ARC+'-r1'
        assert launched==[o.ARC+'-r1',o.READ] and len(writes)==2
        reject(lambda:o.archive_verify(dict(arc,scenes={}),rec))
        reject(lambda:o.route('outside',o.ARC,rec))
        reject(lambda:o.archive_job(dict(front(),truth='bad'),rec))
    print('PASS offline IO recovery: 5-slot bound, 4+8, no solve, restart, reverse order, damaged evidence rejected')
if __name__=='__main__':check()
