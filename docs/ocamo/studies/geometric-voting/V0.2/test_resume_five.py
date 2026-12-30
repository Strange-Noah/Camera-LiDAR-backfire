"""Offline five-slot regression. No private data, submissions or connection."""
import contextlib,io
from unittest.mock import patch
from types import SimpleNamespace
import resume_five as v
import replay_readback as rb
import test_throughput as prior
from resume_five import p,g,ensure,digest,enc

def reject(fn):
    try:fn()
    except ValueError:return
    raise AssertionError('accepted corrupt proof')

def sample():
    blobs={str(i):('mock%d'%i).encode() for i in range(56)}
    src={u:dict(parts=[dict(bytes=len(b),sha256=digest(b))],trace=digest(b+bytes(1)),sha256=digest(b)) for u,b in blobs.items()}
    def build():
        tasks=[dict(uid=u,trace=a['trace'],blob=[[[u,a['sha256'],'']],a['sha256'],'pieces'],journal='test') for u,a in src.items()]
        return dict(tasks=tasks,n=40,mode='replay',resume=True)
    return blobs,src,build

def replay():
    blobs,src,build=sample()
    for used in (0,47,53,56):
        done=dict.fromkeys(list(src)[:used],'digest')
        job=v.prepare(build(),src,done)
        assert len(job['tasks'])==56-used and job['processes']==1
        check=[]
        def read(ref):
            u=ref[0][0][0];check.append(u)
            return blobs[u]
        reports=[dict(uid=t['uid'],sha256=src[t['uid']]['sha256'],trace=t['trace'],bytes=len(blobs[t['uid']]),states=320) for t in job['tasks']]
        with patch.object(rb,'progress',lambda *a,**kw:None):
            proof,reverse=rb.verify(job,reports,read,lambda b:b,lambda b,n:8*n)
            assert check==list(reversed(list(src)))
            reject(lambda:rb.verify(job,reports,lambda x:b'corrupt',lambda b:b,lambda b,n:8*n))
        report=dict(proof=proof,reverse=reverse,reports=reports,processes=1)
        assert len(v.reconcile(src,done,report,40))==56
        reject(lambda:v.reconcile(src,done,dict(report,reverse={}),40))
    j=dict(uid='1',states=320,frames=40,bytes=len(blobs['1']),spec='hash',trace=src['1']['trace'],sha256=src['1']['sha256'])
    assert v.validate_journal(j,'hash',src['1'],40)=='1'
    for k in ('trace','sha256','bytes','states','spec','frames'):
        reject(lambda:v.validate_journal(dict(j,**{k:None}),'hash',src['1'],40))
    reject(lambda:v.prepare(dict(build(),truth=True),src,{}))

def reattach():
    blobs,src,build=sample()
    owner=SimpleNamespace(owned=True,poll=lambda:True)
    base='v02-s011b00-d28a-check'
    spec={};writes={};claims={base};outputs={}
    def pages(**kw):
        return [dict(CommonPrefixes=[dict(Prefix=g.ref(k)) for k in claims])]
    server=SimpleNamespace(get_paginator=lambda x:SimpleNamespace(paginate=pages),list_objects_v2=lambda **kw:dict(KeyCount=0))
    def register(tag,modules,ids):
        claims.add(tag)
        spec[g.ref(tag)+'spec.json']=enc(dict(parent=p.BASE,tag=tag,modules=modules,scope='replay',expected='test'))
        spec[g.ref(tag)+'expected.json']=enc(dict(episodes=ids,n=40))
    def submit(tag,job,secs,execute):
        assert execute and tag not in claims and job['processes']==1
        ids=[x['uid'] for x in job['tasks']]
        assert ids==list(src)[47:] and len(job['reverse'])==56
        register(tag,v.r.gate.fingerprint(g.modules()),ids)
        outputs[tag]=dict(processes=1,proof={u:src[u]['sha256'] for u in ids},
           reverse={u:b['sha256'] for u,b in src.items()},
           reports=[dict(uid=u,states=320,trace=src[u]['trace'],bytes=len(blobs[u]),sha256=src[u]['sha256']) for u in ids])
    def inspect(tag,retire):
        if tag==base:raise ValueError('terminal failure')
        return True
    with contextlib.ExitStack() as stack:
        for k,val in dict(B='test',s=server,exists=spec.__contains__,get=lambda k,*a:spec[k],
                           inspect=inspect,submit=submit,accepted=outputs.__getitem__).items():
            stack.enter_context(patch.object(g,k,val,create=True))
        stack.enter_context(patch.object(p,'slots',lambda:(0,set())))
        stack.enter_context(patch.object(v.r,'ORIGINAL',lambda k,b:writes.setdefault(k,b)))
        stack.enter_context(patch.object(v,'checkpoint',lambda *a:dict.fromkeys(list(src)[:47],'verified')))
        init=lambda:v.Five(owner,v.r.gate.source())
        ctl=init();ctl.sources[base]=(src,40)
        register(base,ctl.identity,list(src))
        try:ctl.step(base,40500,build)
        except p.Pending:pass
        else:raise AssertionError('missing submission')
        assert not outputs and ctl.delay[base+'-r1']>0
        ctl.delay[base+'-r1']=0
        try:ctl.step(base,40500,build)
        except p.Pending:pass
        else:raise AssertionError('missing retry')
        assert len(outputs)==1
        ctl=init();ctl.sources[base]=(src,40)
        assert base+'-r1' in ctl.claimed and len(ctl.step(base,40500,build)['proof'])==56 and len(outputs)==1
        assert v.RECOVERY+base+'-verified.json' in writes
        passed=[]
        def op(tag):
            if tag=='heavy':raise v.LocalStop('replay retry budget')
            passed.append(tag)
        ctl.cycle(['heavy','independent'],op)
        assert 'heavy' in ctl.blocks and passed==['independent']
        ctl.cycle(['heavy'],op)
        reject(ctl.pause)
        reject(lambda:ctl.cycle(['other'],lambda t:ensure(False,'invalid signature')))

def test():
    replay()
    with contextlib.redirect_stdout(io.StringIO()):
        reattach()
        with patch.object(prior.fast,'Fast',v.Five):prior.trial(5)
    print('PASS synthetic only: single process, reverse 56, 47+9 resume, restart, damage checks, local failure isolation, 4 to 5, 420 jobs, 10872 unique IDs and freeze')
if __name__=='__main__':test()
