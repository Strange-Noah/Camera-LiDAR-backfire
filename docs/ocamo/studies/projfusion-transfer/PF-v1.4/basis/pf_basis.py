"""Same 2 x 24 PF-v1.4 tracks. No labels, reference streams or score files here."""
from contextlib import ExitStack
import gzip
from pathlib import Path
import sys
import tarfile
import numpy as np
from online13 import CHANNELS, Tracker, advance, validate
from transport import enc, unpack
from pipeline import frames, prepare, validate_group

# Rotate LiDAR coordinates about z. Fixed nominal directions, independent of
# the injected angle and any per-scene installation. nuScenes LiDAR y forward.
YAW = dict(zip(CHANNELS, (0., 55., -55., 180., -110., 110.)))
PROBES = (90., 180.)

def rotation(degrees):
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    B = np.eye(4)
    B[:2, :2] = [[c, -s], [s, c]]
    return B

class Rebased:
    """Tracker stays physical. Only the frozen encoder sees the new frame."""
    def __init__(self, engine, degrees):
        self.engine, self.B = engine, rotation(degrees)
        self.identity = degrees == 0
        self.max_camera_error = 0.

    def run(self, image, xyz, K, x, lock, seed):
        if self.identity:
            return self.engine.run(image, xyz, K, x, lock, seed)
        B = self.B
        q = np.ascontiguousarray(xyz.astype(np.float64) @ B[:3, :3].T, dtype='f')
        y = x @ B.T
        # Compare the actual float32 point arrays in physical camera coordinates.
        err = np.max(np.abs(xyz @ x[:3,:3].T + x[:3,3] -
                            (q @ y[:3,:3].T + y[:3,3])))
        self.max_camera_error = max(float(err), self.max_camera_error)
        assert validate(y) and err < 5e-5
        # Model outputs camera-local left increments. No conjugation.
        steps = self.engine.run(image, q, K, y, lock, seed)
        return [(twist, d, z @ B) for twist, d, z in steps]

def panel(ar, j):
    jobs, it = unpack(ar, 40)
    jobs = jobs[24*j:24*(j+1)]
    assert len(jobs)==24 and len(set(r['id'] for r in jobs))==24
    assert {(r['camera'], r['arm'], r['crop']) for r in jobs} == {
        (c,a,m) for c in CHANNELS for a in ('3D','6D') for m in ('initial','current')}
    return jobs, it

def tracker(engine, r, angle):
    return Tracker(Rebased(engine, angle), r['camera'], r['start'], r['arm'], r['crop'])

def run(root, engine):
    with ExitStack() as stack:
        groups = [panel(stack.enter_context(tarfile.open(root/f'input{j}','r:')),j)
                  for j in range(2)]
        jobs = [r for group,_ in groups for r in group]
        assert len({r['id'] for r in jobs}) == 48
        streams = {m:stack.enter_context(gzip.open(root/(m+'.gz'),'wb',compresslevel=2))
                   for m in ('original','virtual','probes')}
        paths = {m:[tracker(engine,r,0 if m=='original' else YAW[r['camera']]) for r in jobs]
                 for m in ('original','virtual')}
        for i in range(40):
            inputs = []
            for rows,it in groups:
                obs = frames(it)
                inputs.extend(prepare(r,obs) for r in rows)
            control = []
            for mode,tracks in paths.items():
                # Same scalar backend and order as angles27a; distinct recurrent states.
                out = [advance([t],[f])[0] for t,f in zip(tracks,inputs)]
                validate_group(jobs,out,i)
                for k,(job,x) in enumerate(zip(jobs,out)):
                    assert x['status'] in ('OK','NO_POINTS')
                    if mode=='virtual' and (not i or job['crop']=='initial'):
                        assert control[k]['sample_hash']==x['sample_hash']
                    x['basis_error_m']=tracks[k].backend.max_camera_error
                    streams[mode].write(enc([job['id'],x])+b'\n')
                if mode=='original': control=out
            if i==0:
                for k,(job,f) in enumerate(zip(jobs,inputs)):
                    if job['camera']!='CAM_FRONT': continue
                    for a in PROBES:
                        tr = tracker(engine,job,a)
                        x = tr.update(f)
                        assert x['sample_hash']==control[k]['sample_hash'] and x['status']=='OK'
                        streams['probes'].write(enc([job['id'],a,x])+b'\n')
            p = root/'tmp.snap'
            p.write_bytes(enc(dict(stage='basis',frames=i+1,rows=96*(i+1))))
            p.replace(root/'snapshot.json')

if __name__=='__main__':
    import torch
    from pf_backend import Backend, load_frozen
    torch.manual_seed(12)
    run(Path(sys.argv[1]), Backend(load_frozen()))
