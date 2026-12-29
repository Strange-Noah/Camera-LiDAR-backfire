"""Synthetic end-to-end comparison of both archive workers, without any accounts."""
from pathlib import Path
import tempfile,sys,subprocess,io,tarfile,json
from contextlib import ExitStack
from unittest.mock import patch

def verify():
    import cv2,numpy as np
    import archive_cpu as fast, baseline_archive as base,fast_runtime as rt
    from cloudio import digest,enc
    seq=39
    names=[[f'samples/c{c}/{t}' for t in range(seq)] for c in range(7)]
    rng=np.random.default_rng(13)
    memory=io.BytesIO()
    with tarfile.open(mode='w:gz',fileobj=memory) as archive:
        for c,channel in enumerate(names):
            for i,n in enumerate(channel):
                if c<6:
                    image=np.zeros((900,1600),np.uint8)
                    cv2.line(image,(150+i,150+12*c),(450-i,350+11*c),255,2)
                    b=cv2.imencode('.png',image)[1].tobytes()
                else:
                    raw=rng.normal(size=(2000,5)).astype('<f4')
                    raw[:,4]=np.arange(len(raw))%32
                    b=raw.tobytes()
                info=tarfile.TarInfo(n);info.size=len(b)
                archive.addfile(info,io.BytesIO(b))
    buf=memory.getvalue()
    chunks=[buf[i:i+47000] for i in range(0,len(buf),47000)]
    job=dict(route='route',keep=['synthetic'],parts=list(range(len(chunks))),
             archive=digest(buf),dest={'synthetic':list(range(7))},journal={'synthetic':'closure'})
    def fetch(k):
        return enc(dict(synthetic=names)) if k=='route' else chunks[k]
    def test(mod):
        result={};events=[]
        def persist(k,v):
            assert k not in result
            if k=='closure':assert list(result)==list(range(7))
            result[k]=v
            return dict(bytes=len(v),sha256=digest(v))
        def heartbeat(job,phase,**kw):
            if phase=='archive-front':events.append(kw['channel'])
        with ExitStack() as stack:
            stack.enter_context(patch.object(mod,'fetch',fetch))
            for x in [mod,rt]:
                stack.enter_context(patch.object(x,'progress',heartbeat))
                stack.enter_context(patch.object(x,'persist',persist))
            response=mod.prepare(job)
        assert events==list(range(7)) and len(result)==8
        return result,response
    b,old=test(base);x,new=test(fast)
    assert b==x and new['scenes']==old['scenes']
    print('SYNTHETIC: 39 x 7 samples, exact front blobs and scene journal',sum(map(len,x.values())),new['pipeline'])

if __name__=='__main__':
    if len(sys.argv)>1:verify()
    else:
        import gateway as g,speed_bundle as speed
        src=speed.build(g.modules)
        src['baseline_archive.py']=g.modules()['archive_cpu.py']
        with tempfile.TemporaryDirectory() as d:
            for name,body in src.items():Path(d,name).write_text(body)
            x=Path(d,'test_archive.py');x.write_bytes(Path(__file__).read_bytes())
            subprocess.run([sys.executable,'-u',str(x),'synthetic'],check=True)
