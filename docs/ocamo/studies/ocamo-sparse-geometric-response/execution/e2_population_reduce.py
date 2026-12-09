"""Independently reduce only the complete frozen E2 Validation population."""
import io
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
import sys
import tarfile
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'f4-cohort'))
import controller as c

a=c.archive
POSES=('initial','Original OCaMo','Conditional v1','N2')
SEEDS=tuple(f'random_{value}' for value in range(20261130,20261135))

def verified(ref):
    return json.loads(a.checked_bytes(ref))

def read_track(job):
    ordinal,ref=job
    identity=verified(ref)
    assert identity['track']==ordinal and identity['historical_test_locked']
    assert set(identity['streams'])==set(POSES)
    observations=[]
    for pose,artifact in identity['streams'].items():
        with tarfile.open(fileobj=io.BytesIO(a.checked_bytes(artifact))) as bundle:
            source=json.load(bundle.extractfile('result.json'))
        assert source['track']==ordinal and source['pose_stream']==pose and source['partition']=='validation'
        assert [f['frame'] for f in source['frames']]==list(range(40))
        for frame in source['frames']:
            observed=frame['results']
            expected=observed[SEEDS[0]]['0.1']['count']
            random=[observed[s]['0.1'] for s in SEEDS]
            assert all(x['count']==expected for x in random)
            random_values=[x['mass_recall'] for x in random]
            if any(x is None for x in random_values):
                continue
            for name,values in observed.items():
                if name in SEEDS or '0.1' not in values:
                    continue
                row=values['0.1']
                if row['count']==expected and row['mass_recall'] is not None:
                    observations.append((pose,name,row['mass_recall'],row['mass_recall']-mean(random_values)))
    return ordinal,observations

def main():
    marker=Path('e2cohort/population-selection-evidence-ref.json')
    if marker.exists():
        verified(c.read(marker))
        return
    while True:
        queue=c.read(Path('e2cohort/queue-r2-ref.json'))
        states=verified(queue)
        if set(states['completed'])==set(map(str,range(24))):
            break
        time.sleep(120)
    pop=verified(c.read(Path('e3-t-validation-population-ref.json')))
    scene={r['ordinal']:r['scene'] for r in pop['trajectories']}
    assert len(scene)==24
    rows=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    with ThreadPoolExecutor(4) as pool:
        for ordinal,x in pool.map(read_track,[(int(k),v) for k,v in states['completed'].items()]):
            for pose,name,value,gain in x:
                rows[pose,name][scene[ordinal]][ordinal].append((value,gain))
    stats=[]
    for (pose,name),data in sorted(rows.items()):
        frame_count=sum(len(v) for t in data.values() for v in t.values())
        row={'pose':pose,'selector':name,'matched_frames':frame_count,
             'complete_population':frame_count==24*40}
        if row['complete_population']:
            per_scene=np.asarray([np.mean([np.mean(x,axis=0) for x in tracks.values()],axis=0)
                                  for _,tracks in sorted(data.items())])
            assert len(per_scene)==4
            draw=np.random.default_rng(20261130).integers(0,4,size=(2000,4))
            differences=per_scene[:,1][draw].mean(axis=1)
            row.update(scene_mean_recall=float(per_scene[:,0].mean()),
                       scene_mean_gain=float(per_scene[:,1].mean()),
                       gain_ci95=np.quantile(differences,[.025,.975]).tolist())
        stats.append(row)
    ref=a.save('SGR_E2_COMPLETE_POPULATION_MATCHED_EVIDENCE.json',{
        'status':'MATCHED_MASS_RECALL_REDUCED_DEPLOYMENT_TIMING_REQUIRED',
        'historical_test_locked':True,'validation_tracks':24,'poses':list(POSES),
        'source':queue,'statistics':stats,'selector_frozen':False})
    c.write(marker,ref)
    print(ref,flush=True)

if __name__=='__main__':
    main()
