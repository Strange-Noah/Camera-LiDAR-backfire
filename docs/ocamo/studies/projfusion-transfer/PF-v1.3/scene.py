"""Inference side. Only initial estimates and observations arrive here. No scoring keys."""
from time import perf_counter
from online13 import Tracker,CHANNELS,Prepared,advance,shared
import numpy as np
def replay(backend,job,observations,sink,batch=96):
    """One scene. sink(frame_index, records, timing) is append-only until scene commit.
    The loader must be chronological and decode each camera observation exactly once.
    """
    if batch<1 or not job:raise ValueError('empty batch')
    ids=[row['id'] for row in job]
    if len(set(ids))!=len(ids):raise ValueError('duplicate')
    trackers=[Tracker(backend,r['camera'],r['start'],r['arm'],r['crop']) for r in job]
    for i,(frames,seeds) in enumerate(observations):
        if set(frames)!=set(CHANNELS) or len(set(f.sample for f in frames.values()))!=1:
            raise ValueError('incomplete or mismatched observations')
        t0=perf_counter()
        inputs={c:shared(f) for c,f in frames.items()}
        if any(v.camera!=k for k,v in inputs.items()):raise ValueError('camera mismatch')
        t1=perf_counter()
        records=[]
        for st in range(0,len(trackers),batch):
            rows=job[st:st+batch]
            packet=[Prepared(**vars(inputs[r['camera']]),crop_seed=seeds[r['seed_key']][0],
                        model_seed=seeds[r['seed_key']][1]) for r in rows]
            step=advance(trackers[st:st+batch],packet)
            for r,record in zip(rows,step):
                if record['status']=='OK' and len(record['steps'])!=3:raise ArithmeticError('step count')
                records.append((r['id'],record))
        if len(records)!=len(job):raise ValueError('lost trajectory')
        sink(i,records,dict(shared_seconds=t1-t0,elapsed_seconds=perf_counter()-t0))
