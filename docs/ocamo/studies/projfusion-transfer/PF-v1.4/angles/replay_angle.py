"""Matches the development order of PF-v1.4 prior/fallback.py without scores."""
from contextlib import ExitStack
from pathlib import Path
import gzip,json,sys,tarfile,time
import numpy as np,torch
from pf_backend import Backend,load_frozen
from fast import Shared
from transport import unpack,enc
from pipeline import frames,prepare,validate_group
from online13 import Tracker,advance

root=Path(sys.argv[1])
def stream(net,mode):
    tic=time.monotonic()
    backend=Backend(net) if mode=='scalar' else Shared(net,24)
    with ExitStack() as stack:
        groups=[];tracks=[];jobs=[]
        for j in range(2):
            ar=stack.enter_context(tarfile.open(root/f'input{j}','r:'))
            job,it=unpack(ar,40)
            job=job[24*j:24*(j+1)]
            groups.append((job,it));jobs.extend(job)
            tracks.extend(Tracker(backend,r['camera'],r['start'],r['arm'],r['crop']) for r in job)
        assert len(set(r['id'] for r in jobs))==48
        with gzip.open(root/(mode+'.gz'),'wb',compresslevel=2) as f:
            for i in range(40):
                inputs=[]
                for rows,it in groups:
                    obs=frames(it)
                    inputs.extend(prepare(r,obs) for r in rows)
                out=advance(tracks,inputs)
                validate_group(jobs,out,i)
                for job,x in zip(jobs,out):
                    assert x['status'] in ['OK','NO_POINTS']
                    f.write(enc([job['id'],x])+b'\n')
                if (i+1)%5==0:
                    p=root/'snap.tmp'
                    p.write_bytes(enc(dict(stage=mode,frames=i+1,rows=(i+1)*48,seconds=time.monotonic()-tic)))
                    p.replace(root/'snapshot.json')
if __name__=='__main__':
    torch.manual_seed(12)
    net=load_frozen()
    stream(net,'scalar')
    stream(net,'batch24')

