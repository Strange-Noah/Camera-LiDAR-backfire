"""Materialize the full Xnew Train/Validation cache on disposable capacity."""
from pathlib import Path
from time import time,perf_counter
import shutil,sys
from phase_ii.archive import Archive
from phase_ii.common import PROTOCOL,atomic_json,file_digest,population
from phase_ii.line_a.cloud import frozen_module,load_track
from phase_ii.line_a.exact_cache import ExactTrackCache

root=Path(sys.argv[1]); deadline=int(sys.argv[2]); fixtures=Path('/tmp/ocamo-phase-ii-rc1/base')
archive=Archive(); tracks=population('train')+population('validation')
metadata=archive.camera_metadata(tracks)
data=frozen_module(fixtures,'data')
cache=ExactTrackCache('/tmp/ocamo-staged-exact-cache','Xnew',{'deployment':file_digest(PROTOCOL.parents[1]/'DEPLOYMENT_MANIFEST.json')})
rows=[]
for t in tracks:
    if time()+30>=deadline or shutil.disk_usage(cache.root).free<800_000_000:break
    start=perf_counter()
    obj=cache.get(t,lambda:load_track(archive,t,metadata,data,'Xnew'))
    rows.append(dict(scene=t.scene,camera=t.camera,partition=t.partition,features=len(obj.teacher),
                     seconds=perf_counter()-start))
    atomic_json(root/'XNEW_CACHE_BUILD.json',dict(status='COMPLETE' if len(rows)==108 else 'PARTIAL',
          tracks=len(rows),expected_tracks=108,stage_scratch=str(cache.root),rows=rows))
if len(rows)!=108: raise SystemExit(3)
