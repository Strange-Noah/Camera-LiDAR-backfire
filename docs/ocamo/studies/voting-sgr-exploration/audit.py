"""Recalculate summaries from two published development datasets. No inference."""
import csv,json,sys
from pathlib import Path
import numpy as np

def audit(csv_path,overview):
    with open(csv_path) as f:raw=list(csv.DictReader(f))
    rows=[v for v in raw if v['mode']=='24']
    other=[v for v in raw if v['mode']=='96']
    assert len(rows)==len(other)==48
    assert len({x['index'] for x in rows})==48
    for x,y in zip(rows,other):
        assert all(x[k]==y[k] for k in ['index','scene','arm','view','crop','initial','ref','stable_ref','tail_ref'])
        assert (float(x['tail_ref'])<=1)==(x['stable_ref']=='True')
    def summarize(rs):
        err=np.array([float(x['ref']) for x in rs])
        init=np.array([float(x['initial']) for x in rs])
        return dict(n=len(rs),better=int((err<init).sum()),stable=sum(x['stable_ref']=='True' for x in rs),
                    median_end=float(np.median(err)),median_change=float(np.median(err-init)),
                    min_end=float(err.min()))
    result={}
    for view in ['front','other']:
        rs=[x for x in rows if (x['view']=='CAM_FRONT')==(view=='front')]
        result[view]=summarize(rs)
        for arm in ['6D','3D']:
            for crop in ['current','initial']:
                result[view+'_'+arm+'_'+crop]=summarize([x for x in rs if x['arm']==arm and x['crop']==crop])
        for scene in ['1','2']:
            result[view+'_scene_'+scene]=summarize([x for x in rs if x['scene']==scene])
    q=json.loads(Path(overview).read_bytes())['prefix']
    prefix={}
    for name in ('full:1','T2:0.05','T2:0.1'):
        prefix[name]=[]
        for n in (1,5,10,20,40):
            d=q[f'{name}:{n}']
            assert d['held_total']==3072 and d['tracks']==24
            prefix[name].append([n,d['shared_bank_hit'],d['held_total']-d['held_correct']])
    return dict(pf_reference=result,sgr_prefix_frames_hits_held_errors=prefix)
if __name__=='__main__':
    print(json.dumps(audit(*sys.argv[1:]),sort_keys=True,indent=2))
