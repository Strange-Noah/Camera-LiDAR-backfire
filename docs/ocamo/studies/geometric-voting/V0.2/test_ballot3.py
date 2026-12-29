"""No cloud calls. Uses the assembled worker and the production C++ kernels."""
import os,sys,tempfile,subprocess
from pathlib import Path
def run():
    import gateway as g, tier3_bundle as b
    with tempfile.TemporaryDirectory() as tmp:
        source=b.build(g.modules)
        for name,data in source.items():Path(tmp,name).write_text(data)
        subprocess.run([sys.executable,str(Path(__file__).resolve()),tmp],check=True)
def test(tmp):
    sys.path.insert(0,tmp)
    import numpy as np
    import private_worker as w, judge, ballot3 as c, solver, qa, selftest
    from bench import encode,decode
    from propose import rays
    from cloudio import digest
    from unittest.mock import patch
    selftest.test_engine()
    K=np.array([[1000.,0,800],[0,1000,450],[0,0,1]])
    line=qa.toy()().lines;target=line.mean(1)
    p=rays(line,K)*12;a=rays(target,K)*12
    d=line[:,1]-line[:,0];d/=np.linalg.norm(d,axis=1)[:,None]
    seg=target[:,None]+d[:,None]*np.array([-1,1])[None,:,None]
    I=np.eye(4)
    for n,k,v in [(39,0,0),(40,0,8),(41,8,8)]:
        ix=np.arange(k)
        pic=dict(lines=line[:k],types=ix%2,groups=ix,extended_groups=ix,short=line[:0],size=np.array([1600,900]),
                 tangent=d[:v],arcs=seg[:v],chain=np.arange(v),merged=np.arange(v)+k,xy=target[:v],normal=d[:v,::-1]*[-1,1])
        l=dict(ends=p[:k],groups=ix,types=ix%3,combined=ix,tri=p[:0],tri_idx=np.array([],int),
               E=a[:0],Ed=a[:0],point=a[:v],axis=np.zeros((v,3)),family=np.full(v,3))
        anchor=dict(packet=[(K,I,i,i) for i in range(n)],X=I)
        # Exercise real voting, multi-frame overlap, empty support and historical arm.
        out=[];legacy=[]
        for z,_ in solver.episode([l]*n,[pic]*n,anchor,'mock'):
            slim=c.compact(z)
            assert not set(slim).intersection(['raw','traces','grid','old','expanded'])
            b=w.encode_record(slim);old=w.encode_record(z)
            rev=next(w.records(b));c.compare(z,rev);c.compare(next(w.records(old)),rev)
            if z['t'] in (0,5,n-1):
                import tier3_replay as restore
                win=restore.window(rev,[l]*n,[pic]*n,anchor,'mock')
                for arm,vv in z['states'].items():
                    seq,peaks=restore.order(rev,arm)
                    assert np.array_equal(seq,vv['rank']) and np.array_equal(peaks,vv['peaks'])
                    if arm!='R':
                        for idx in {vv['leader'],len(seq)-1}:
                            details=restore.inspect_pose(rev,win,arm,idx)
                            assert details['information'].shape==(3,3)
            out.append(b);legacy.append(old)
        new=b''.join(out);old=b''.join(legacy)
        assert c.audit(w.records(new),n)==c.audit(w.records(old),n)==8*n
        for q in [np.eye(3),np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])]:
            assert encode(judge.score(old,q,n))==encode(judge.score(new,q,n))
        for bad in [new[:-21],new+legacy[0],legacy[0]+new]:
            try:c.audit(w.records(bad),n)
            except (ValueError,KeyError):pass
            else:raise AssertionError('corrupt or mixed')
        bad=decode(encode(slim));m=bad['members']['all'];m['counts']=m['counts'].copy();m['counts'][0]+=1
        try:c.audit(w.records(b''.join(out[:-1])+w.encode_record(bad)),n)
        except ValueError:pass
        else:raise AssertionError('count damage')
        paths=[]
        for fn,rows in [('scan',[l]*n),('image',[pic]*n)]:
            path=Path(tmp,fn+str(n));data=w.pack(rows);path.write_bytes(data);paths.append((str(path),digest(data)))
        task=dict(uid='sample',observation='mock',anchor=anchor)
        def save(t,b):
            assert b==new
            return dict(bytes=len(b),sha256=digest(b))
        with patch.object(w,'save_episode',save):
            result=w.solve((task,paths,'run'))
        with patch.object(w,'read_episode',lambda _:new):
            t=dict(task,blob=['',digest(new),''],trace=result['trace'])
            assert w.solve((t,paths,'replay'))['trace']==result['trace']
        print('SYNTHETIC PASS',n,k,v,len(old),len(new),flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:run()
    else:test(sys.argv[1])

