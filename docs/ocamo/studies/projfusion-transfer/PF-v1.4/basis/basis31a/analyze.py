"""Offline paired summaries. Standard library only. Run next to paired.json."""
import csv, json, itertools, math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
FRONT = 'CAM_FRONT'
ROT = dict(zip(('CAM_FRONT','CAM_FRONT_RIGHT','CAM_FRONT_LEFT','CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT'),
               (0,55,-55,180,-110,110)))

def check(rows):
    assert len(rows)==48 and [x['index'] for x in rows]==list(range(48))
    expected=set(itertools.product((1,2),ROT,('3D','6D'),('initial','current')))
    assert {(x['scene'],x['view'],x['arm'],x['crop']) for x in rows}==expected
    for x in rows:
        assert x['basis_deg']==ROT[x['view']] and x['scene']==1+x['index']//24
        assert (x['view']==FRONT and set(x['probes'])=={'90.0','180.0'}) or (x['view']!=FRONT and not x['probes'])
        assert x['crop']=='current' or not x['virtual_hash_changes']
        for k in ('archive','original','virtual'):
            y=x[k]
            f=y['frame_deg']
            assert len(f)==40 and all(math.isfinite(v) and 0<=v<=180 for v in f)
            assert y['stable']==(max(f[-5:])<=1) and y['last']==f[-1]
            assert (len(y['step_deg'])==3 and abs(y['step_deg'][-1]-f[0])<1e-7) or (not y['step_deg'] and y['no_points'])
            assert y['max_camera_error_m']<5e-5

def delta(x):
    return x['virtual']['last']-x['original']['last']

def by(xs):
    d=[delta(x) for x in xs]
    r=dict(n=len(xs),d_end=median(d),better=sum(v< -1e-6 for v in d),
           worse=sum(v>1e-6 for v in d),gained=sum(x['virtual']['stable'] and not x['original']['stable'] for x in xs),
           lost=sum(x['original']['stable'] and not x['virtual']['stable'] for x in xs),
           changed_tracks=sum(x['virtual_hash_changes']>0 for x in xs),changed_frames=sum(x['virtual_hash_changes'] for x in xs))
    for k in ('original','virtual'):
        ys=[x[k] for x in xs]
        r[k]=dict(step1=median(y['step_deg'][0] for y in ys) if all(y['step_deg'] for y in ys) else None,
                  frame1=median(y['frame_deg'][0] for y in ys),end=median(y['last'] for y in ys),
                  stable=sum(y['stable'] for y in ys),below_start=sum(x[k]['last']<x['initial'] for x in xs),
                  no_points=sum(y['no_points'] for y in ys),
                  end_le_one=[x['index'] for x in xs if x[k]['last']<=1.],
                  median_end_minus_start=median(x[k]['last']-x['initial'] for x in xs),
                  frame1_below_start=sum(x[k]['frame_deg'][0]<x['initial'] for x in xs))
    return r

def analyze(rows):
    check(rows)
    other=[x for x in rows if x['view']!=FRONT]
    groups={'nonfront':by(other)}
    for c in ROT:groups[c]=by([x for x in rows if x['view']==c])
    for cols in [('scene',),('arm',),('crop',),('arm','crop'),('scene','view'),('scene','arm','crop')]:
        for key in sorted({tuple(x[c] for c in cols) for x in other}):
            name='/'.join(f'{k}={v}' for k,v in zip(cols,key))
            groups[name]=by([x for x in other if tuple(x[c] for c in cols)==key])
    return groups

def table(rows):
    for x in rows:
        a,b=x['original'],x['virtual']
        row={k:x[k] for k in ['index','scene','view','arm','crop','initial','basis_deg']}
        row.update(archive_end=x['archive']['last'],archive_stable=x['archive']['stable'])
        for name,y in [('orig',a),('virt',b)]:
            row.update({name+'_step'+str(i+1):v for i,v in enumerate(y['step_deg'])})
            row.update({name+'_'+k:y[k] for k in ['last','stable','no_points']})
        row.update(delta=delta(x),changed_frames=x['virtual_hash_changes'],max_error_m=b['max_camera_error_m'],
                   archive_max_gap=x['archived_max'],front_max_gap=x['front_control_max'])
        for t in (90,180):row['probe_'+str(t)]=x['probes'].get(str(float(t)),{}).get('delta_deg')
        yield row

def main():
    rows=json.loads((ROOT/'paired.json').read_bytes())
    results=analyze(rows)
    metrics=json.loads((ROOT/'metrics.json').read_bytes())
    for k,m in metrics['by_view'].items():
        row=results[k]
        for x,y in zip(('d_end','better','worse','gained','lost','n'),('median_paired_delta','end_better','end_worse','gained','lost','n')):
            assert row[x]==m[y]
        for arm in ['original','virtual']:
            for x,y in zip(('end','step1','frame1','stable','below_start'),('median_end','median_step1','median_frame1','stable','better_than_initial')):
                assert row[arm][x]==m[arm][y]
    (ROOT/'groups.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    records=list(table(rows))
    with (ROOT/'tracks.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    print('48 paired tracks, 40 frames each, 16 probes. All published group checks passed.')

if __name__=='__main__': main()
