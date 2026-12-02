"""Recover existing accepted receipts. Protected source identities remain on the volume."""
from collections import Counter
import gzip,hashlib,json,sys
from pathlib import Path
from phase_iii.execution import atomic_json,digest

root,prior=map(Path,sys.argv[1:3])
b=Path('/workspace/results/phase-ii-formal/ocamo-phase-ii-formal-1796049877/efficiency-v11/ocamo-phase-ii-recovery-b-1796138561')
def read(path):return json.loads(path.read_bytes())
def archive(name,items):
    path=root/f'{name}.jsonl.gz'
    tmp=path.with_suffix('.partial')
    count=0
    with gzip.open(tmp,'wt',compresslevel=3) as f:
        f.write(json.dumps({'stage':name,'format':'numeric results with source receipt SHA-256'})+'\n')
        for item in items:
            f.write(json.dumps(item,separators=(',',':'),allow_nan=False)+'\n'); count+=1
    tmp.replace(path)
    return {'rows':count,'sha256':digest(path),'bytes':path.stat().st_size,'name':path.name}

def curves():
    for p in sorted((b/'B2_TEST_ABCG_by_track').glob('*/checkpoint.json')):
        s=read(p)['state']; assert s['status']=='accepted'
        o=s['output']
        yield {'track':int(p.parent.name),'sha256':digest(p),**{k:o[k] for k in ('curves','reference_version','reference_accounting','additional_output_frame_evaluations')}}

def b12():
    plan=read(b/'B_FINAL_PLAN_b12.json')
    reuse=read(b/'B12_REUSE.json')
    events=('observation','available_time','start_time','finish_time','candidate','output_time','output_latency','fresh_output',
              'slot_allowance','deadline_miss','slot_overrun','worker_cpu_seconds','frame_evaluations','derivative_frames',
              'intra_frame_steps','quota_boundary','logical_FEU','physical_FEU','support_observations','raee_preparations','raee_fallbacks')
    scenes={}
    for key in sorted(set(plan['cases'])|reuse.keys()):
        split,ord_,arm,slot=key.split('/')
        reused=key in reuse
        p=Path(reuse[key]['path']) if reused else b/'line-b-b12'/split/f'{int(ord_):03}'/f'{arm}-{slot}'/'checkpoint.json'
        raw=p.read_bytes(); sha=hashlib.sha256(raw).hexdigest()
        if reused: assert sha==reuse[key]['sha256']
        state=json.loads(raw)['state']
        assert state['status']=='accepted'
        o=state['output']
        assert len(o['trace'])==40 and 'CPU3M' in o['hardware']
        yield dict(split=split,track=int(ord_),scene=scenes.setdefault(o['scene'],len(scenes)),arm=arm,slot=slot,sha256=sha,reused=reused,
                   trace=[{k:v[k] for k in events if k in v} for v in o['trace']],
                   metrics={k:o[k] for k in ('so3_error','stable_calibration','final_so3_error','quota_boundaries','slot_overruns','next_arrival_misses')})
def stage_s():
    for p in sorted((prior/'stage-s').glob('*/result.json')):
        c=p.with_name('checkpoint.pt')
        yield {'case':p.parent.name,'receipt_sha256':digest(p),
               'checkpoint':{'relative_path':str(c.relative_to(prior)),'sha256':digest(c),'bytes':c.stat().st_size},'result':read(p)}
def recover_a():
    a=archive('stage-s-recovered',stage_s())
    p=prior/'stage-s/S_DONE.json'
    a['complete']=p.is_file() and read(p)['conditions']==a['rows']==30
    atomic_json(root/'A_S_RECEIPT.json',a)
if len(sys.argv)==4:
    recover_a()
else:
    r=read(b/'B_FINAL_QUEUE_STATUS.json')
    assert r['state']=='CLOSED_B2_AND_50_PERCENT_B12'
    a=archive('b2-abcg-by-track',curves())
    d=archive('b12-by-track',b12())
    assert a['rows']==108 and d['rows']==1512
    atomic_json(root/'B_RAW_RECEIPT.json',{'abcg':a,'b12':d,'expected_new':972,'expected_reused':540})
    recover_a()
