"""Trusted, post-inference only. Identity join first, errors in degrees."""
from pathlib import Path
import gzip,json,sys,tarfile
import numpy as np
from transport import enc,unpack,digest
from pipeline import frames,prepare
from online13 import select

def theta(a,b):
    x=np.asarray(a)[:3,:3]@np.asarray(b)[:3,:3].T
    c=np.trace(x)-1
    s=np.linalg.norm([x[2,1]-x[1,2],x[0,2]-x[2,0],x[1,0]-x[0,1]])
    return float(np.degrees(np.arctan2(s,c)))
def stream(path,keys):
    d={k:[] for k in keys}
    with gzip.open(path,'rb') as f:
        for line in f:
            if line[:1]!=b'[':continue
            k,x=json.loads(line)
            if k in d:d[k].append(x)
    assert all(len(row)==40 for row in d.values())
    return d
def series(root):
    results=[]
    for j in range(2):
        with tarfile.open(root/f'input{j}','r:') as ar:
            jobs,it=unpack(ar,40)
            jobs=jobs[24*j:24*(j+1)]
            score=json.loads((root/f'score{j}').read_bytes())
            keys=[r['id'] for r in jobs]
            ref=stream(root/'scalar.gz',keys)
            variants={'24':stream(root/'batch24.gz',keys),'96':stream(root/f'rows{j}.gz',keys)}
            for t in range(40):
                obs=frames(it)
                for z,job in enumerate(jobs):
                    k=job['id'];gt=score[k];a=ref[k][t]
                    assert gt['cohort']=='T565' and all(job[p]==gt[p] for p in ('camera','arm','crop'))
                    f=prepare(job,obs)
                    def recover(x):
                        mat=np.array(x['screening_X'])
                        ids,count=select(f.points,mat,f.K,f.crop_seed)
                        h=digest(ids.astype('<i8').tobytes())
                        return ids, bool(h==x['sample_hash'] and count==x['visible'])
                    for mode,run in variants.items():
                        b=run[k][t]
                        assert a['token']==b['token']==f.sample and a['camera']==b['camera']==job['camera']
                        assert a['status'] in ('OK','NO_POINTS') and b['status'] in ('OK','NO_POINTS')
                        changed=a['sample_hash']!=b['sample_hash']
                        ordered=overlap=None
                        if changed:
                            ia,oka=recover(a);ib,okb=recover(b)
                            if oka and okb and len(ia)==len(ib)==8192:
                                ordered=int(np.sum(ia!=ib))
                                overlap=int(np.minimum(np.bincount(ia,minlength=len(f.points)),np.bincount(ib,minlength=len(f.points))).sum())
                        er=theta(a['after'],gt['true']);eb=theta(b['after'],gt['true'])
                        gap=theta(a['after'],b['after'])
                        assert abs(eb-er)<=gap+1e-5
                        def center(r):
                            m=np.asarray(r['after']);return -m[:3,:3].T@m[:3,3]
                        step=[theta(x[2],y[2]) for x,y in zip(a['steps'],b['steps'])]
                        maxmat=max([np.max(np.abs(np.asarray(a['after'])-b['after']))]+[np.max(abs(np.asarray(x[2])-y[2])) for x,y in zip(a['steps'],b['steps'])])
                        results.append(dict(scene=j+1,index=24*j+z,frame=t+1,mode=mode,view=job['camera'],arm=job['arm'],crop=job['crop'],
                            fork=changed,initial=theta(job['start'],gt['true']),before_gap=theta(a['before'],b['before']),
                            gap=gap,ref=er,batch=eb,delta=eb-er,step=step,maxmat=float(maxmat),center_gap_m=float(np.linalg.norm(center(a)-center(b))),
                            status_same=a['status']==b['status'],visible_ref=a['visible'],visible_batch=b['visible'],different_positions=ordered,common_points=overlap))
    assert len(results)==3840
    return results
if __name__=='__main__':
    root=Path(sys.argv[1])
    rows=series(root)
    (root/'angles.json').write_bytes(enc(rows))
    check={}
    for mode in ('24','96'):
        out=[]
        for ids in (range(48),range(4),[24+4*c+c%4 for c in range(6)]):
            sub=[r for r in rows if r['mode']==mode and r['index'] in ids]
            out.append(dict(n=len(sub),forks=sum(r['fork'] for r in sub),maxmat=max(r['maxmat'] for r in sub),
                maxangle=max(r['gap'] for r in sub),maxerrdelta=max(abs(r['delta']) for r in sub)))
        check[mode]=out
    (root/'snapshot.json').write_bytes(enc(dict(stage='angles',checks=check)))

