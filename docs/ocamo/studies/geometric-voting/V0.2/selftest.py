import numpy as np
from types import SimpleNamespace
from scipy.optimize import linear_sum_assignment
import weak_reference as ref
import queries as q

def geometry():
    rng=np.random.default_rng(828)
    a=ref.unit(rng.normal(size=(70,3)))
    b=ref.unit(a+.001*rng.normal(size=a.shape))
    arcs=np.stack([a,b],axis=1);index=q.Index(arcs)
    test=ref.unit(rng.normal(size=(1000,3)))
    d=ref.distance(test,arcs)
    for limit in (.04,.3,1.8):
        v=index.distance(test,limit)
        assert np.array_equal(np.isfinite(v),d<=limit)
        np.testing.assert_allclose(v[d<=limit],d[d<=limit],atol=1e-10)
    slots=np.arange(8);w=np.ones(8)*.1
    u=ref.exp(np.array([.04,-.07,.016]))
    f=SimpleNamespace(slots=slots,weight=w,canny=index,a=a[:8]@u,coarse=None)
    U,log=q.weak([f]);R,_=ref.propose([(f.a,w,arcs)])
    np.testing.assert_allclose(U,R,atol=1e-10)
    H,ids,axis=q.combine(np.eye(3)[None],U[:2],U)
    assert len(ids['N'])==len(ids['C']) and len(ids['A'])==3
    assert np.array_equal(ids['C'],ids['G'])
    print('nearest, weak grid and placebo OK',len(test),len(U))

def matching():
    rng=np.random.default_rng(84)
    for n in range(1,30):
        pairs=rng.integers(n,size=(4*n,2));w=rng.uniform(.01,1,len(pairs))
        got=q.assignment(pairs,w)
        m=np.zeros((n,n))
        np.maximum.at(m,tuple(pairs.T),w)
        x,y=linear_sum_assignment(-m)
        assert abs(w[got].sum()-m[x,y].sum())<1e-10
        assert all(len(set(row))==len(got) for row in pairs[got].T)
    assert q.assignment([[0,0],[0,1],[1,0]],[1.,.25,.75]).tolist()==[1,2]
    assert q.assignment([[0,0],[0,1],[1,0]],[1.,.25,.65]).tolist()==[0]
    assert q.assignment([[0,0],[0,0]],[1.,1.]).tolist()==[0]
    print('sparse matching, alternative edges and ties OK')
if __name__=='__main__':geometry();matching()

def test_engine():
    from solver import episode,encode,decode,audit
    from supplement import chains,image_plus,lidar_plus
    import cv2
    from propose import rays
    import engine,qa
    from fusion import score,rank,polish,measure,matches
    from supplement import Frame
    from queries import cluster
    from cloudio import ensure
    K=np.array([[1000.,0,800],[0,1000,450],[0,0,1]])
    line=qa.toy()().lines
    target=line.mean(1)
    p=rays(line,K)*12
    a=rays(target,K)*12
    axis=line[:,1]-line[:,0];d=axis/np.linalg.norm(axis,axis=1)[:,None]
    seg=target[:,None]+d[:,None]*np.array([-1,1])[None,:,None]
    I=np.eye(4)
    def build(n,weak=True):
        ix=np.arange(n)
        t=len(line) if weak else 0
        pic=dict(lines=line[:n],types=ix%2,groups=ix,extended_groups=ix,short=line[:0],
                 size=np.array([1600,900]),tangent=d[:t],arcs=seg[:t],chain=np.arange(t),merged=np.arange(t)+n,
                 xy=target[:t],normal=d[:t,::-1]*[-1,1])
        l=dict(ends=p[:n],groups=ix,types=ix%3,combined=ix,tri=p[:0],tri_idx=np.array([],int),
               E=a[:0],Ed=a[:0],point=a[:t],axis=np.zeros((t,3)),family=np.full(t,3))
        return l,pic
    for n,weak,count in [(0,False,6),(0,True,2),(8,True,2)]:
        l,pic=build(n,weak)
        anchor=dict(packet=[(K,I,i,i) for i in range(count)],X=I)
        def run():return [encode(x) for x,t in episode([l]*count,[pic]*count,anchor,'unit')]
        data=run();assert data==run()
        assert audit(map(decode,data),count)==count*8
        v=decode(data[0])
        from private_worker import encode_record
        from judge import score as eval_score
        result=eval_score(b''.join(encode_record(decode(r)) for r in data),np.eye(3),count)
        assert len(result['frames'])==count and result['summary']['hold']['terminal']==0.
        if not weak:assert all(v['idle'] for v in result['summary'].values())
        if not weak:assert all(not s['moved'] for s in v['states'].values())
        if not n and weak:assert len(v['pools']['B'])==1 and len(v['weak'])>0
        from bench import Ledger
        prev=engine.new_state();ledger=Ledger();views=[]
        for t,row in enumerate(data):
            views.append(engine.View(t,l,pic,K,I,I))
            w=views[-5:];U,k,_,_=engine.hypotheses(w)
            states=engine.decide(w,U,k,[ledger.access(f,U)[1] for f in w])
            engine.publish(states,prev)
            rec=decode(row)
            assert np.array_equal(rec['old']['pool'],U)
            assert encode(decode(encode(states['V3'])))==encode(rec['states']['R'])
        if n:
            f=Frame(0,l,pic,K,I,I,'unit')
            e=measure(f,np.eye(3)[None]);m=matches(f,e,1,'all')[0]
            z=score([f],np.eye(3),[m],['C'])['C']
            assert z['clusters']>=3 and abs(z['eig'].sum()-z['total'])<1e-10
            assert z['geo']<=z['total']+1e-12
            assert np.allclose(polish([f],np.eye(3),z,'G','all')[0],np.eye(3))
    ids,n=cluster([0,0,1,2],np.tile([0,0,1],(4,1)),np.tile([0,1,0],(4,1)),np.array([10.,10.,10.2,12.]))
    assert ids.tolist()==[0,1,0,2]
    im=np.zeros((900,1600),np.uint8);cv2.line(im,(150,150),(450,350),255,2)
    v=image_plus(cv2.imencode('.png',im)[1].tobytes())
    assert len(v['arcs']) and len(v['lines'])
    random=np.random.default_rng(203)
    raw=random.normal(size=(2000,5)).astype('<f4');raw[:,4]=np.arange(2000)%32
    v=lidar_plus(raw.tobytes())
    assert len(v['tree']) and len(v['point'])
    print('R compatibility, eight-arm replay, empty support, weak-only, cluster, real extraction code OK')
if __name__=='__main__':test_engine()

def test_deployment():
    from private_worker import pack,unpack,records,encode_record
    from bench import encode
    import gateway as g,os
    from unittest.mock import patch
    buf={'a':np.ones((4,3)), 'b':[np.zeros(0),11], 'c':np.empty((0,2,3))}
    assert encode(buf)==encode(unpack(pack(buf)))
    assert len(list(records(encode_record(buf)*40)))==40
    try:list(records(encode_record(buf)[:-1]))
    except ValueError:pass
    else:raise AssertionError('truncation')
    for i in (0,1):
        for j in range(84):assert g.history('v01-cpu%d-1228a'%i,'episodes/%03d.parquet'%j)['bytes']>0
    g.prefix=g.ref('v02-probe-unit')
    with patch.object(g,'sign',return_value=['local-only','','']),patch.dict(os.environ,{'OCAMO_REVISION':'0'*40}):
        g.submit('v02-probe-unit',dict(mode='probe'),900,False)
    print('offline bootstrap compile, archive headers and truncation OK')
if __name__=='__main__' and __import__('pathlib').Path(__file__).with_name('gateway.py').exists():test_deployment()

def test_job():
    import private_worker as w, tempfile,os
    from bench import encode
    from pathlib import Path
    from cloudio import digest
    from solver import audit
    import cv2
    from panel import blind
    from unittest.mock import patch
    from prepare_v import CAM
    I=np.eye(4)
    im=np.zeros((900,1600),np.uint8)
    image=w.extract((0,cv2.imencode('.png',im)[1].tobytes()))
    raw=np.array([[1.,0.,1.,1.,i] for i in range(32)],'<f4')
    laser=w.extract((6,raw.tobytes()))
    with tempfile.TemporaryDirectory() as d:
        paths=[]
        for label,b in [('L',w.pack([laser]*39)),('I',w.pack([image]*39))]:
            p=Path(d,label);p.write_bytes(b);paths.append((str(p),digest(b)))
        K=np.array([[1000.,0,800],[0,1000,450],[0,0,1]])
        a=blind(I,[(K.tolist(),I.tolist(),i,i) for i in range(39)],np.eye(3))
        job=dict(uid='u',anchor=a,observation='obs',out='fake')
        saved={}
        def save(k,b):
            saved[k]=b
            return dict(bytes=len(b),sha256=digest(b))
        with patch.object(w,'persist',side_effect=save):
            r=w.solve((job,paths,'run'))
        assert r['states']==312
        job.update(blob=['fake',r['sha256'],''],trace=r['trace'])
        with patch.object(w,'fetch',return_value=saved['fake']):
            r2=w.solve((job,paths,'replay'))
        assert r['trace']==r2['trace'] and r['sha256']==r2['sha256']
        print('synthetic 39-frame persisted episode replay',r['states'])
if __name__=='__main__':test_job()

def test_recovery():
    import formal as fc
    from unittest.mock import patch
    import gateway as g
    from cloudio import enc
    mock={'p':{'key':'private/one','sha256':'aa','trace':'tt','journal':'jj'}}
    pop={'population':{'s':{'frames':39}}}
    def step(tag,seconds,make):
        if tag.endswith('check'):return {'proof':{'p':'aa'}}
        assert tag.endswith('-r1')
        return {'proof':{'q':'bb'}}
    with patch.object(g,'exists',side_effect=lambda k:k.endswith('v02-zz/partial.json')),patch.object(g,'get',return_value=enc(mock)),patch.object(fc,'step',side_effect=step):
        for i in range(2):
            r=fc.run_batch('v02-zz',['p','q'],pop,'m','s','f',[])
            assert set(r)=={'p','q'} and r['p']==mock['p'] and '-r1' in r['q']['key']
    print('mock: journal accepted, missing UID only, repeat recovery OK')
if __name__=='__main__' and __import__('pathlib').Path(__file__).with_name('formal.py').exists():test_recovery()

def test_collection():
    from concurrent.futures import Future
    from unittest.mock import patch
    import private_worker as p
    import time
    slots=[dict(uid=u,journal='journal-'+u) for u in ('x','y','z')]
    job=dict(mode='pressure',spec='sha',n=40,tasks=slots)
    def exercise(failures):
        fs={};pulses=[];saved=[]
        for i,t in enumerate(slots):
            f=Future();fs[f]=t
            if i in failures:f.set_exception(failures[i])
            else:f.set_result(dict(uid=t['uid'],sha256='digest',bytes=9,states=320,trace='trace',wall=1.,peak=100))
        def save(k,b):
            saved.append(k)
            return dict(sha256='saved')
        with patch.object(p,'as_completed',side_effect=lambda a:iter(a)),patch.object(p,'persist',side_effect=save),patch.object(p,'progress',side_effect=lambda j,ph,**kw:pulses.append((ph,kw))):
            try:
                out=p.collect(job,fs,time.monotonic())
            except ValueError as exc:
                assert str(exc)=='V3 decision' and failures
            else:
                assert not failures and len(out)==3
        assert saved==[t['journal'] for i,t in enumerate(slots) if i not in failures]
        assert len(pulses)==3 and pulses[-1][1]['done']==len(saved)
        if failures:
            assert pulses[0][0]==pulses[-1][0]=='draining'
            assert len(pulses[-1][1]['failures'])==len(failures)
            assert 'opaque-private-value' not in repr(pulses)
    exercise({})
    exercise({0:ValueError('V3 decision')})
    exercise({0:OSError('opaque-private-value'),1:ValueError('V3 decision')})
    print('synthetic pressure failure isolation, later journals and refusal of incomplete shards OK')
if __name__=='__main__':test_collection()

def test_restore_ranges():
    import salvage as s
    from unittest.mock import patch
    data=b'x'*((8<<20)+17)
    etag='"'+s.hashlib.md5(data,usedforsecurity=False).hexdigest()+'"'
    def get(url,headers,**kw):
        assert headers['If-Match']==etag and not kw['allow_redirects']
        a,b=map(int,headers['Range'][6:].split('-'))
        return SimpleNamespace(status_code=206,content=data[a:b+1],
                   headers={'Content-Range':f'bytes {a}-{b}/{len(data)}','ETag':etag})
    t=dict(size=len(data),url='synthetic',etag=etag)
    with patch.object(s.requests,'get',get):
        assert s.ranged(t)==data
    with patch.object(s.requests,'get',return_value=SimpleNamespace(status_code=200)):
        try:s.ranged(t)
        except ValueError:return
        raise AssertionError('unverified range')
if __name__=='__main__':test_restore_ranges()

def test_piece_io():
    import private_worker as p
    from cloudio import digest
    from unittest.mock import patch
    st={}
    def save(dst,b):
        st[dst[1][0]]=b
        return dict(sha256=digest(b),bytes=len(b))
    def get(src):
        b=st[src[0]]
        if digest(b)!=src[1]:raise ValueError('digest')
        return b
    raw=b'abcdefghijk'
    outputs=[[None,[i,'','']] for i in range(4)]
    with patch.object(p,'persist',save),patch.object(p,'fetch',get):
        x=p.save_episode(dict(out=[None,['desc','','']],pieces=outputs),raw,3)
        source=[[[i,q['sha256'],''] for i,q in enumerate(x['parts'])],x['sha256'],'pieces']
        assert len(x['parts'])==4 and p.read_episode(source)==raw
        st[1]=b'bad'
        try:p.read_episode(source)
        except ValueError:return
        raise AssertionError('part verification')
if __name__=='__main__':test_piece_io()

def test_membership():
    from inventory_check import membership
    a,b,c,d=[bytes([j])*16 for j in range(4)]
    wanted={a:'u',b:'u',c:'v'}
    assert membership(wanted,[('01',a+d+b),('02',c)])=={'u':'01','v':'02'}
    for invalid in [[('01',a+c)], [('01',a+b+c+a)], [('01',a),('02',b+c)], [('01',a+b+c+b'.')]]:
        try:membership(wanted,invalid)
        except ValueError:continue
        raise AssertionError('invalid member index accepted')
if __name__=='__main__':test_membership()
