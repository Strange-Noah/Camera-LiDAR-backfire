"""Post-inference scorer. Joins by immutable task and sample identity."""
import gzip
import json
from pathlib import Path
import sys
import tarfile
import numpy as np
from pf_basis import CHANNELS, YAW, PROBES, panel
from transport import enc

def angle(x,y):
    r=np.asarray(x)[:3,:3] @ np.asarray(y)[:3,:3].T
    s=np.linalg.norm([r[2,1]-r[1,2],r[0,2]-r[2,0],r[1,0]-r[0,1]])
    return float(np.degrees(np.arctan2(s,np.trace(r)-1)))

def read(path,ids):
    rows={k:[] for k in ids}
    with gzip.open(path,'rb') as f:
        for line in f:
            k,x=json.loads(line)
            rows[k].append(x)
    for vs in rows.values():
        assert len(vs)==40 and len({x['token'] for x in vs})==40
        for i,x in enumerate(vs):
            assert x['status'] in ('OK','NO_POINTS')
            assert len(x['steps'])==(3 if x['status']=='OK' else 0)
            if i: assert np.allclose(x['before'],vs[i-1]['after'],atol=1e-10,rtol=0)
    return rows

def grade(root):
    jobs=[];gt={}
    for j in range(2):
        with tarfile.open(root/f'input{j}','r:') as ar:
            group,_=panel(ar,j)
        truth=json.loads((root/f'score{j}').read_bytes())
        for row in group:
            k=row['id']; y=truth[k]
            assert y['cohort']=='T565' and all(row[x]==y[x] for x in ('camera','arm','crop'))
            gt[k]=y['true']
        jobs.extend(group)
    assert len(gt)==48
    a,b,old=[read(root/(name+'.gz'),gt) for name in ('original','virtual','archived')]
    probes={}
    with gzip.open(root/'probes.gz','rb') as f:
        for line in f:
            k,d,x=json.loads(line)
            assert k in a and d in PROBES and (k,d) not in probes
            assert x['token']==a[k][0]['token'] and x['sample_hash']==a[k][0]['sample_hash']
            probes[k,d]=x
    assert len(probes)==16
    rows=[]
    for i,job in enumerate(jobs):
        k=job['id']; G=gt[k]; cam=job['camera']
        def quality(xs):
            assert np.allclose(job['start'],xs[0]['before'],atol=1e-9,rtol=0)
            errs=[angle(x['after'],G) for x in xs]
            first=xs[0]
            return dict(step_deg=[angle(st[2],G) for st in first['steps']],
                frame_deg=errs,stable=max(errs[-5:])<=1.,last=errs[-1],
                no_points=sum(x['status']=='NO_POINTS' for x in xs),
                max_camera_error_m=max(x.get('basis_error_m',0.) for x in xs))
        for t,(x,y,z) in enumerate(zip(a[k],b[k],old[k])):
            for p in ('token','camera','arm','crop'):
                assert x[p]==y[p]==z[p] and (p=='token' or x[p]==job[p])
            if t==0 or job['crop']=='initial':assert x['sample_hash']==y['sample_hash']
            if t==0:assert x['sample_hash']==z['sample_hash']
        probe={}
        if cam=='CAM_FRONT':
            for d in PROBES:
                x=probes[k,d]
                probe[str(d)]=dict(step_deg=[angle(s[2],G) for s in x['steps']],
                        delta_deg=angle(x['after'],a[k][0]['after']))
        rows.append(dict(scene=i//24+1,index=i,view=cam,arm=job['arm'],crop=job['crop'],
                         initial=angle(job['start'],G),basis_deg=YAW[cam],
                         original=quality(a[k]),virtual=quality(b[k]),archive=quality(old[k]),
                         virtual_hash_changes=sum(x['sample_hash']!=y['sample_hash'] for x,y in zip(a[k],b[k])),
                         front_control_max=max(angle(x['after'],y['after']) for x,y in zip(a[k],b[k])) if cam=='CAM_FRONT' else None,
                         archived_max=max(angle(x['after'],y['after']) for x,y in zip(a[k],old[k])),
                         probes=probe))
    return rows

def summary(rows):
    assert len(rows)==48 and sorted(x['index'] for x in rows)==list(range(48))
    def group(xs):
        assert len(xs) in (8,40)
        out=dict(n=len(xs))
        for name in ('archive','original','virtual'):
            z=[x[name] for x in xs]
            out[name]=dict(stable=sum(x['stable'] for x in z),
                    median_step1=float(np.median([v['step_deg'][0] for v in z])) if all(v['step_deg'] for v in z) else None,
                    median_frame1=float(np.median([v['frame_deg'][0] for v in z])),
                    median_end=float(np.median([v['last'] for v in z])),
                    better_than_initial=sum(x[name]['last']<x['initial'] for x in xs))
        delta=[x['virtual']['last']-x['original']['last'] for x in xs]
        out.update(median_paired_delta=float(np.median(delta)),
                   gained=sum(x['virtual']['stable'] and not x['original']['stable'] for x in xs),
                   lost=sum(x['original']['stable'] and not x['virtual']['stable'] for x in xs),
                   end_better=sum(d< -1e-6 for d in delta),end_worse=sum(d>1e-6 for d in delta))
        return out
    per={c:group([x for x in rows if x['view']==c]) for c in CHANNELS}
    per['nonfront']=group([x for x in rows if x['view']!='CAM_FRONT'])
    front=[x for x in rows if x['view']=='CAM_FRONT']
    return dict(by_view=per,front_control_max_deg=max(x['front_control_max'] for x in front),
                archived_max_deg=max(x['archived_max'] for x in rows),
                archived_stability_changes=sum(x['archive']['stable']!=x['original']['stable'] for x in rows),
                front_probes_deg={str(a):float(np.median([x['probes'][str(a)]['delta_deg'] for x in front])) for a in PROBES},
                max_camera_error_m=max(x['virtual']['max_camera_error_m'] for x in rows))
if __name__=='__main__':
    root=Path(sys.argv[1])
    out=grade(root)
    (root/'paired.json').write_bytes(enc(out))
    (root/'metrics.json').write_bytes(enc(summary(out)))
