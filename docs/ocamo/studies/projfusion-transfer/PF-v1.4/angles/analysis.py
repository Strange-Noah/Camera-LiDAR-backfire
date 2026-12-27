"""Reduce the authorized angle table. No sensor data, poses, GPU or new inference."""
from pathlib import Path
import csv, io, json, statistics
import numpy as np

def dist(xs):
    if not xs:return dict(n=0)
    a=np.array(xs,dtype=float)
    assert np.isfinite(a).all()
    return dict(n=len(xs),mean=float(np.mean(a)),p50=float(np.median(a)),
                p90=float(np.quantile(a,.9)),maximum=float(a.max()))

def observe(rows):
    if not rows:return dict(n=0)
    gaps=[r['gap'] for r in rows]
    d=[r['delta'] for r in rows]
    return dict(n=len(rows),gap=dist(gaps),above_1=sum(v>1 for v in gaps),
                above_5=sum(v>5 for v in gaps),abs_delta=dist([abs(v) for v in d]),
                signed_mean=statistics.mean(d),error_disagreement=sum((r['ref']<=1)!=(r['batch']<=1) for r in rows))

def track(xs):
    assert [r['frame'] for r in xs]==list(range(1,41))
    assert all(len({r[k] for r in xs})==1 for k in ('index','view','crop','arm','scene','initial','mode'))
    assert xs[0]['before_gap']<1e-8
    for a,b in zip(xs,xs[1:]):assert abs(a['gap']-b['before_gap'])<1e-8
    for r in xs:
        assert 0<=r['gap']<=180 and abs(r['delta'])<=r['gap']+1e-5
        assert 0<=r['ref']<=180 and 0<=r['batch']<=180 and r['delta']==r['batch']-r['ref']
        if r['step']:assert abs(r['step'][-1]-r['gap'])<1e-8
    r=xs[-1]
    changed=[x for x in xs if x['fork']]
    first=changed[0] if changed else None
    return dict(**{k:r[k] for k in ('index','scene','view','arm','crop','initial','gap','ref','batch','delta')},
                first=first['frame'] if first else None,forks=len(changed),
                peak=max(x['gap'] for x in xs),peak_frame=max(xs,key=lambda x:x['gap'])['frame'],
                first_before=first['before_gap'] if first else None, first_after=first['gap'] if first else None,
                stable_ref=all(x['ref']<=1 for x in xs[-5:]),stable_batch=all(x['batch']<=1 for x in xs[-5:]),
                tail_ref=max(x['ref'] for x in xs[-5:]),tail_batch=max(x['batch'] for x in xs[-5:]))
def summarize(ts):
    if not ts:return dict(n=0)
    return dict(**observe(ts),forked=sum(bool(t['forks']) for t in ts),
                peak=dist([t['peak'] for t in ts]),mean_ref=statistics.mean(t['ref'] for t in ts),
                mean_batch=statistics.mean(t['batch'] for t in ts),stable_ref=sum(t['stable_ref'] for t in ts),
                stable_batch=sum(t['stable_batch'] for t in ts),
                lost=[t['index'] for t in ts if t['stable_ref'] and not t['stable_batch']],
                gained=[t['index'] for t in ts if t['stable_batch'] and not t['stable_ref']],
                delta_gt_1=sum(t['delta']>1 for t in ts),delta_lt_minus1=sum(t['delta']< -1 for t in ts))
def reduce(rows,receipt):
    assert len(rows)==3840
    trajectory={};result={}
    for mode in ('24','96'):
        xs=[r for r in rows if r['mode']==mode]
        assert len(xs)==1920
        tracks=[[x for x in xs if x['index']==i] for i in range(48)]
        ts=[track(track_rows) for track_rows in tracks]
        assert len(set((t['scene'],t['view'],t['arm'],t['crop']) for t in ts))==48
        assert sorted(set(t['scene'] for t in ts))==[1,2]
        for key in ('current','initial'):assert sum(t['crop']==key for t in ts)==24
        for selected,check in zip([range(48),range(4),[24+4*j+j%4 for j in range(6)]],receipt['measurement']['checks'][mode],strict=True):
            cut=[x for x in xs if x['index'] in selected]
            assert check==dict(n=len(cut),forks=sum(x['fork'] for x in cut),
                maxmat=max(x['maxmat'] for x in cut),maxangle=max(x['gap'] for x in cut),
                maxerrdelta=max(abs(x['delta']) for x in cut))
        forks=[x for x in xs if x['fork']]
        first=[x for x in forks if x['frame']==ts[x['index']]['first']]
        prefix=[x for x in xs if x['frame']<(ts[x['index']]['first'] or 41)]
        suffix=[x for x in xs if x['frame']>=(ts[x['index']]['first'] or 41)]
        assert len(prefix)+len(suffix)==1920
        groups=dict(all=ts,forked=[t for t in ts if t['forks']],never=[t for t in ts if not t['forks']],
            current=[t for t in ts if t['crop']=='current'],initial=[t for t in ts if t['crop']=='initial'],
            far=[t for t in ts if t['initial']>1],
            previous_96_subset_2=[ts[24+4*j+j%4] for j in range(6)])
        by_frame=dict(all=xs,changed=forks,first=first,pre_or_never=prefix,since_first=suffix,
                same_after_first=[x for x in suffix if not x['fork']],
                previous_96_subset_2=[x for x in xs if x['index'] in [24+4*j+j%4 for j in range(6)]])
        by_frame.update({key:[x for x in xs if x['crop']==key] for key in ('initial','current')})
        if mode=='96':
            prev=by_frame['previous_96_subset_2']
            by_frame['changed_in_previous_96_subset_2']=[x for x in prev if x['fork']]
        result[mode]=dict(status_mismatches=sum(not x['status_same'] for x in xs),
            frames={k:observe(v) for k,v in by_frame.items()},final={k:summarize(v) for k,v in groups.items()},
            first_internal=[dist([x['step'][j] for x in first if len(x['step'])==3]) for j in range(3)],
            first_before=dist([x['before_gap'] for x in first]),
            reordered=dist([x['different_positions'] for x in forks if x['different_positions'] is not None]),
            common=dist([x['common_points'] for x in forks if x['common_points'] is not None]),
            max_internal=max(v for x in xs for v in x['step']),
            max_frame=max(xs,key=lambda x:x['gap']),max_final=max(ts,key=lambda x:x['gap']),
            biggest_loss=max(ts,key=lambda x:x['delta']),biggest_gain=min(ts,key=lambda x:x['delta']))
        trajectory[mode]=ts
    for i in range(48):
        pairs=[[x for x in rows if x['mode']==m and x['index']==i] for m in ('24','96')]
        for x,y in zip(*pairs,strict=True):
            assert all(x[k]==y[k] for k in ('frame','view','arm','crop','initial','ref','scene','visible_ref'))
    return result,trajectory
def rounded(o):
    if isinstance(o,float):return float(format(o,'.10g'))
    if isinstance(o,list):return [rounded(x) for x in o]
    if isinstance(o,dict):return {k:rounded(v) for k,v in o.items()}
    return o
if __name__=='__main__':
    from packctl import base,get,sha
    root=Path(__file__).resolve().parent
    key=base+'angles27a/'
    raw=get(key+'done')
    receipt=json.loads(raw)
    assert receipt['stage']=='verified' and receipt['readback'] and receipt['freeze']=='c8a10b18e9a8a925581ca8078ea5e5d3841e8cb3dd6a8b5dbae9921205bcc283'
    if (root/'delivery.json').exists():assert sha(raw)==json.load(open(root/'delivery.json'))['done_sha256']
    rows=json.loads(get(key+'angles.json',receipt['outputs']['angles.json']['sha256']))
    result,ts=reduce(rows,receipt)
    old24=json.load(open(root.parent/'negative.json'))['comparisons'][1]
    old96=json.load(open(root.parent/'preflight.json'))['independent']['checks']
    for mode,slot,n,forks,mat in [('24',0,old24['n'],old24['sample_forks'],old24['maxdelta']),
           *[('96',j+1,q['matched'],q['sample_forks'],q['drift']) for j,q in enumerate(old96)]]:
        check=receipt['measurement']['checks'][mode][slot]
        result[mode].setdefault('previous_check_agreement',[]).append(dict(n=n,old_forks=forks,old_maxmat=mat,
            same_n_forks_and_maxmat=(n==check['n'] and forks==check['forks'] and abs(mat-check['maxmat'])<1e-10)))
    table=io.StringIO()
    writer=csv.DictWriter(table,fieldnames=['mode',*ts['24'][0]],lineterminator='\n')
    writer.writeheader()
    for mode,items in ts.items():
        for row in items:writer.writerow(dict(mode=mode,**rounded(row)))
    for name,blob in [('findings.json',json.dumps(rounded(result),sort_keys=True,indent=2,allow_nan=False)+'\n'),
                      ('tracks.csv',table.getvalue())]:
        path=root/name
        if path.exists():assert path.read_text()==blob
        else:path.write_text(blob)
    print('verified',sha(raw),receipt['timings'],receipt['elapsed'],receipt['measurement']['checks'])
