"""No cloud APIs, SDK credentials, or real scene identities are used by these tests."""
from unittest.mock import patch
from contextlib import ExitStack
import formal as f
import gateway as g
import os
from panel import key,select,matrix
from prepare_v import CAM
from cloudio import enc,digest,ensure

def check_registration():
    K=[[900.,0,400],[0,900.,300],[0,0,1.]]
    tokens=list(map(str,range(40)))
    tr=dict(tokens=tokens,camera=CAM[1],partition='train')
    assert f.registered_K(dict(track=tr,i=83,K=[K]*40),83)==[K]*40
    row=dict(track=dict(tr,partition='validation'),i=0,
             camera=[dict(token=t,camera=CAM[1],intrinsics=K) for t in tokens],
             packets=[dict(token=t) for t in tokens])
    assert f.registered_K(row,84)==[K]*40
    for broken in [dict(row,i=84),dict(row,packets=row['packets'][::-1]),dict(row,camera=row['camera'][:-1]),
                   dict(row,track=dict(row['track'],camera=CAM[2]))]:
        try:f.registered_K(broken,84)
        except ValueError:continue
        raise AssertionError('mismatched validation identity')
def interrupted_readback():
    tag='v02-meta-d28a'
    with patch.object(f.time,'sleep'),patch.object(g,'accepted',return_value={'verified':True}), \
         patch.object(g,'inspect',side_effect=[TimeoutError(),None,ValueError('Kaggle status'),False,True]), \
         patch.object(g,'submit',side_effect=RuntimeError('check exact remote slug before retry: 1')) as submit:
        assert f.step(tag,7200,dict)=={'verified':True}
        submit.assert_called_once()
    for error in (ValueError('terminal failure'),ValueError('readback'),ValueError('version')):
        with patch.object(g,'inspect',side_effect=error),patch.object(g,'submit') as submit:
            try:f.step(tag,7200,dict)
            except ValueError as exc:assert exc is error
            else:raise AssertionError('integrity failure ignored')
            submit.assert_not_called()
    with patch.object(f.time,'sleep'),patch.object(g,'inspect',side_effect=[None,None]),patch.object(g,'submit') as submit:
        try:f.step(tag,7200,dict)
        except ValueError as exc:assert str(exc)=='missing claim after submission'
        else:raise AssertionError('lost claim accepted')
        submit.assert_called_once()

def trial(repair=False):
    a={'x':dict(camera=0,anchor=dict(X=[0.0],packet=[1]),observation='a')}
    assert not f.changed_inputs(a,a)
    assert f.changed_inputs(a,{'x':dict(a['x'],anchor=dict(X=[1.e-16],packet=[1]))})==['x']
    for b in [{'x':dict(a['x'],camera=1)}, {'x':dict(a['x'],anchor=dict(X=[0.0],packet=[2]))},{}]:
        try:f.changed_inputs(a,b)
        except ValueError:continue
        raise AssertionError('mismatched identity or packet')
    import mac_d28a,tempfile
    with tempfile.TemporaryDirectory() as d:
        with open(d+'/test.lock','a') as a,open(d+'/test.lock','a') as b:
            assert mac_d28a.exclusive(a) and not mac_d28a.exclusive(b)
    try:mac_d28a.run(None,None,['other','0'*64])
    except ValueError as exc:assert str(exc)=='d28a Mac scope'
    else:raise AssertionError('wrong study accepted')
    check_registration()
    interrupted_readback()
    def row(i,g):
        return dict(release='trainval',approved_dev=True,log=str(i),frames=40,streams=7,split=g)
    base={str(i):row(i%10,'fit' if i<12 else 'inner' if i<14 else 'validation') for i in range(18)}
    pool={str(i):row(i%57,'candidate') for i in range(20,400)}
    print("SIMULATION ONLY: no sensor inputs, real predictions or network")
    pop=select(base,pool);m=matrix(pop)
    inputs={s:dict(index=i,anchors=dict(sha256=key(s,'anchors')),truth=dict(sha256=key(s,'truth')),tasks={}) for i,s in enumerate(pop)}
    for u,(s,c,j,n) in m.items():inputs[s]['tasks'][u]=CAM.index(c)
    routes={'01':dict(ids=list(pop),sha256=key('route'))}
    meta=dict(population=pop,events=len(m),inputs=inputs,new_logs=47,routes=routes)
    proof=dict(population=digest(enc(pop)),matrix=digest(enc(m)),routing=digest(enc({s:'01' for s in pop})),
               frames=138*40,states=10872*40*8)
    f.match_coverage(proof,meta,m)
    for modified in [dict(meta,routes={'02':routes['01']}),dict(meta,routes={**routes,'03':routes['01']}),
                     dict(meta,population={**pop,'0':dict(pop['0'],frames=41)})]:
        try:f.match_coverage(proof,modified,m)
        except ValueError:continue
        raise AssertionError('changed sample or route accepted')
    artifacts={};history={};submitted=set();finished=set();receipts={}
    def sign(k,w=False,interval='',sha=''):return [k,sha,interval]
    def verified(tag):return history[tag]
    for i in (0,1):
        v=inputs[str(i)]
        for mode in ('pressure','replay'):
            history[f'v02-{mode}{i}-zz']=dict(inputs=v['anchors']['sha256'],reports=[dict(wall=200.) for u in v['tasks']],
                                         proof={u:key('verified',u) for u in v['tasks']})
        if repair:
            v['anchors']['sha256']=key('formal',i)
            submitted.update(sorted(v['tasks'])[(24,27)[i]:])
        else:submitted.update(v['tasks'])
    def correction(i,entry,old_hash):
        assert repair and old_hash!=entry['anchors']['sha256']
        return dict(index=i,ids=sorted(entry['tasks'])[:(24,27)[i]],tag='v02-front%d-d28a'%i,
                    front=[dict(blob=dict(sha256=key('old',i,c)),frames=40) for c in range(7)])
    def demo(i):
        v=history[f'v02-replay{i}-zz']
        return {u:dict(key='mock/'+u,sha256=h) for u,h in v['proof'].items()},v
    def step(tag,seconds,build):
        g.prefix=g.ref(tag)
        if tag in receipts:return receipts[tag]
        if tag.startswith('v02-meta'):return meta
        job=build()
        if job['mode']=='archive':
            out=dict(scenes={s:[dict(blob=dict(sha256=key('cam',s,c)),frames=40) for c in CAM+('LIDAR_TOP',)] for s in job['keep']})
        elif job['mode']=='run':
            ids={t['uid'] for t in job['tasks']}
            ensure(not ids&submitted and 'truth' not in job and len(ids)==len(job['tasks']),'unique')
            ensure(all(len(t['pieces'])==48 for t in job['tasks']),'segmented outputs')
            if 'fitfix' in tag:
                i=int(tag.split('fitfix')[1][0])
                assert len(ids)==(24,27)[i] and job['anchors'][1]==key('formal',i)
                assert all(job['front'][str(c)][0]==g.ref('v02-front%d-d28a'%i)+'front/%d.bin'%c for c in range(7))
            submitted.update(ids)
            out=dict(proof={u:key('pred',u) for u in ids})
        else:
            ensure(submitted==set(m) and g.ref('v02-plan-d28a')+'predictions.json' in artifacts,'lock first')
            ensure(job['mode']=='score','scoring')
            ids={t['uid'] for t in job['tasks']}
            ensure(not ids&finished and set(job['prediction_lock'])==ids,'scoring duplicate')
            finished.update(ids)
            out=dict(results=[dict(uid=u,sha256=key('result',u)) for u in ids])
        receipts[tag]=out
        return out
    with ExitStack() as e:
        e.enter_context(patch.dict(os.environ,{'OCAMO_REVISION':'0'*40}))
        for k,v in {'exists':lambda k:k in artifacts,'get':artifacts.__getitem__,'put':artifacts.__setitem__,
                   'connect':lambda:None,'accepted':verified,'sign':sign}.items():
            e.enter_context(patch.object(g,k,v))
        e.enter_context(patch.object(f,'parts',lambda:{'01':dict(parts=[],sha256=key('test'))}))
        e.enter_context(patch.object(f,'coverage',lambda sha:proof))
        e.enter_context(patch.object(f,'step',step))
        e.enter_context(patch.object(f,'pressure_receipts',demo))
        e.enter_context(patch.object(f,'resolve_fit',correction))
        f.dispatch('d28a','1'*64)
        ensure(len(finished)==len(submitted)==10872,'population')
        old=dict(artifacts);n=len(receipts)
        f.dispatch('d28a','1'*64)
        assert artifacts==old and len(receipts)==n
        print('synthetic 138-scene scheduling and idempotent second traversal OK',len(finished))
if __name__=='__main__':trial();trial(True)
