"""Separate preflight session. Validate both durable streams, replay selected rows with
the single-trajectory reference, and confirm that a completed task cannot be reclaimed.
Receives no original calibration or labels. Never writes a production result."""
from pathlib import Path
import numpy as np,tarfile,sys,hashlib,json,gzip,time
from transport import unpack,enc,digest,run_packet
from online13 import Tracker,advance,select
from pipeline import frames,prepare
from pf_backend import Backend,load_frozen
import torch

def recovery(root):
    net=load_frozen()
    backend=Backend(net)
    result=[]
    for j in range(2):
        rec=json.loads((root/f'receipt{j}').read_bytes())
        p=(root/f'input{j}').read_bytes()
        n=rec['frames']
        assert digest(p)==rec['input_sha256']
        # The complete task is an empty submission in a fresh session.
        assert run_packet(None,p,rec['input_sha256'],n,done=rec['trajectories'])==(None,{})
        hashes={k:hashlib.sha256() for k in rec['trajectories']}
        with tarfile.open(root/f'input{j}','r:') as tar:
            jobs,it=unpack(tar,n)
            assert len(jobs)==len(hashes)==264 and {r['id'] for r in jobs}==set(hashes)
            # Preselected by position, independent of recovery outcomes.
            subset=jobs[:4] if j==0 else [jobs[24+4*c+c%4] for c in range(6)]
            wanted={r['id']:[] for r in subset}
            seen=dict.fromkeys(hashes,0);empty={};previous={};okay=0
            with gzip.open(root/f'rows{j}.gz','rb') as f:
                frame=-1
                for line in f:
                    row=json.loads(line)
                    if isinstance(row,dict):
                        frame+=1
                        assert row['i']==frame
                        continue
                    k,x=row
                    assert seen[k]==frame
                    seen[k]+=1
                    hashes[k].update(line)
                    if k in previous:assert previous[k]==x['before']
                    previous[k]=x['after']
                    if x['status']=='NO_POINTS':
                        assert x['visible']==0 and x['steps']==[] and x['before']==x['after']
                        assert x['sample_hash']==digest(b'')
                        empty.setdefault(frame,[]).append((k,x))
                    else:
                        assert x['status']=='OK' and len(x['steps'])==3 and x['visible']>0
                        okay+=1
                    if k in wanted:wanted[k].append(x)
            assert set(seen.values())=={n}
            assert {k:h.hexdigest() for k,h in hashes.items()}==rec['trajectories']
            tracks=[Tracker(backend,r['camera'],r['start'],r['arm'],r['crop']) for r in subset]
            drift=[];forks=[];statuses=0
            for i in range(n):
                inputs=frames(it)
                for k,x in empty.get(i,[]):
                    r=next(jb for jb in jobs if jb['id']==k)
                    f=prepare(r,inputs)
                    mat=r['start'] if r['crop']=='initial' else np.asarray(x['before'])
                    assert x['token']==f.sample and np.array_equal(mat,x['screening_X'])
                    selected,count=select(f.points,mat,f.K,f.crop_seed)
                    assert count==0 and len(selected)==0
                actual=advance(tracks,[prepare(r,inputs) for r in subset])
                for idx,(r,row) in enumerate(zip(subset,actual)):
                    ref=wanted[r['id']][i]
                    assert row['token']==ref['token']
                    statuses+=int(ref['status']!=row['status'])
                    if ref['sample_hash']!=row['sample_hash']:forks.append([idx,i])
                    drift.append(max([float(np.max(np.abs(row['after']-ref['after'])))]+[float(np.max(np.abs(x[2]-y[2]))) for x,y in zip(row['steps'],ref['steps'])]))
                if i%10==9:
                    (root/'snapshot.json').write_bytes(enc(dict(stage='replay',packet=j,frames=i+1)))
            result.append(dict(scene=j,n=n,empty_reprojected=sum(map(len,empty.values())),valid=okay,matched=len(drift),drift=max(drift),sample_forks=len(forks),
                first_fork=forks[:1],status_mismatch=statuses,
                passed=bool(max(drift)<=1e-5 and not forks and statuses==0)))
    return dict(recovered=528,duplicate_skipped=528,checks=result,passed=all(x['passed'] for x in result))
if __name__=='__main__':
    root=Path(sys.argv[1])
    torch.manual_seed(12)
    r=recovery(root)
    (root/'snapshot.json').write_bytes(enc(r))
