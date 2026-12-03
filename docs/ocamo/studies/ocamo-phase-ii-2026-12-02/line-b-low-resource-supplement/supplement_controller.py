"""Freeze the development slot, authorize from measured pilot throughput, then run."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import gzip, json, os, subprocess, sys, time
from statistics import mean
import numpy as np
from phase_ii.common import PROTOCOL,atomic_json,file_digest
root=Path(sys.argv[1]);deadline=int(sys.argv[2])
old=Path('/workspace/results/phase-ii-formal/ocamo-phase-ii-formal-1796049877/efficiency-v11/ocamo-phase-ii-recovery-b-1796138561')
script=Path(__file__).with_name('supplement_replay.py')
cfg=script.with_name('supplement.json')
cpu=sorted(os.sched_getaffinity(0))
def read(p):return json.loads(p.read_bytes())
def paths(s):return sorted((root/s).glob('*/*/*.json'))
def stage(s,expected):
    locked=root/f'{s}-DONE.json'
    if locked.exists():
        assert read(locked)['cells']==expected and len(paths(s))==expected
        return read(locked)['elapsed']
    started=time.monotonic()
    workers=[]
    for i in (0,1):
        with (root/f'{s}-{i}.log').open('ab') as log:
            workers.append(subprocess.Popen(['taskset','-c',str(cpu[i]),sys.executable,'-B',str(script),
                 str(root),str(old),str(deadline),str(i),s],stdout=log,stderr=log))
    codes=[w.wait() for w in workers]
    count=len(paths(s))
    if set(codes) <= {0,75} and count < expected and (time.time()+50>=deadline or (root/'BUDGET_STOP').exists()):
        atomic_json(root/f'{s}-lease-checkpoint.json',dict(status='WORK_LEASE_CUTOFF',cells=count,required=expected))
        raise SystemExit(75)
    assert codes==[0,0] and count==expected,(s,codes,count,expected)
    elapsed=time.monotonic()-started
    atomic_json(locked,dict(cells=count,elapsed=elapsed))
    return elapsed
def export(name,sources):
    filename=root/(name+'.jsonl.gz')
    with gzip.open(filename.with_suffix('.partial'),'wt',compresslevel=4) as f:
        f.write(json.dumps(dict(dataset=name,config_sha256=file_digest(cfg)))+'\n')
        for p in sources:
            raw=p.read_bytes()
            f.write(json.dumps(dict(sha256=sha256(raw).hexdigest(),**json.loads(raw)),separators=(',',':'),allow_nan=False)+'\n')
    filename.with_suffix('.partial').replace(filename)

if len(sys.argv)>3 and sys.argv[3]=='resume':
    for name,count in [('benchmark',108),('pilot',40),('validation',440)]:
        assert read(root/f'{name}-DONE.json')['cells']==count and len(paths(name))==count
    freeze=read(root/'FREEZE.json')
    assert freeze['fixed_wall_s']==0.023165933205746114
    assert freeze['config_sha256']==file_digest(cfg)
    assert read(root/'PILOT_ADMISSION.json')['admitted']
    before=len(paths('feu'))
    stage('feu',8)
    if not (root/'FEU_RECOVERY_ACCEPTED.json').exists():
        export('validation-feu',paths('feu'))
        atomic_json(root/'FEU_RECOVERY_ACCEPTED.json',{'previous_valid':before,'total':8,'frozen_validation_reused':480})
    else:
        assert read(root/'FEU_RECOVERY_ACCEPTED.json')['total']==8
    # Reuse admission and advance the durable queue within the already-authorized lease.
    if deadline-time.time()<120:raise SystemExit(75)
    stage('test',2160)
    atomic_json(root/'STAGE_COMPLETE.json',{'status':'STAGE_COMPLETE','benchmark':108,'validation':480,'feu':8,'test':2160})
    export('historical-test-supplement',paths('test'))
    atomic_json(root/'SUPPLEMENT_COMPLETE.json',dict(validation=480,test=2160,feu=8,benchmark=108))
    raise SystemExit(0)

stage('benchmark',108)
bench=[read(p) for p in paths('benchmark')]
assert Counter(r['partition'] for r in bench)=={'train':84,'validation':24}
rows=[v for r in bench for v in r['trace']]
full=[v for v in rows if v.get('frame_evaluations')==7 and v['fresh_output']]
assert full and len(full)>=.8*len(rows)
q=lambda s:np.quantile(s,[.5,.95,.99]).tolist()
freeze=dict(config_sha256=file_digest(cfg),population_sha256=file_digest(PROTOCOL/'population.json'),
            fixed_wall_s=float(np.quantile([x['output_latency'] for x in full],.95)),
            source='Train + Validation only, complete 7-evaluation on-time stencil',
            complete_stencils=len(full),frames=len(rows),
            optimizer_cpu_mean_s=mean(x['total_optimizer_cpu_s'] for x in full),
            optimizer_cpu_p50_p95_p99_s=q([x['total_optimizer_cpu_s'] for x in full]),
            worker_cpu_p50_p95_p99_s=q([x['worker_cpu_seconds'] for x in full]),
            stencil_objective_wall_p50_p95_p99_s=q([x['objective_wall_s'] for x in full]),
            full_stencil_wall_p50_p95_p99_s=q([x['total_optimizer_wall_s'] for x in full]),
            update_latency_p50_p95_p99_s=q([x['output_latency'] for x in full]),
            optimizer_cpu_to_physical_period=sum(x['total_optimizer_cpu_s'] for x in rows)/sum(x['physical_period_s'] for x in rows),
            metered_cpu_to_physical_period=sum(x['worker_cpu_seconds'] for x in rows)/sum(x['physical_period_s'] for x in rows),
            archive_prep_p50_p95_p99_s=q([x['prep_seconds'] for x in bench]),
            e2e_p50_p95_p99_s=q([x['end_to_end_prepared_replay_s'] for x in bench]))
frozen=root/'FREEZE.json'
if frozen.exists():
    old_freeze=read(frozen)
    if old_freeze!=freeze:
        assert abs(old_freeze['fixed_wall_s']-0.00899553601630032)<1e-12
        assert abs(freeze['fixed_wall_s']-0.023165933205746114)<1e-12
        assert not (root/'test-DONE.json').exists()
        legacy=root/'legacy-original-matched-8p996ms'
        legacy.mkdir(exist_ok=True)
        for section in ('pilot','validation','test'):
            for track in (root/section).glob('*'):
                src=track/'original-matched'
                target=legacy/section/track.name/'original-matched'
                if src.is_dir():
                    target.parent.mkdir(parents=True,exist_ok=True)
                    src.rename(target)
        for marker in ('pilot-DONE.json','validation-DONE.json','test-DONE.json','PILOT_ADMISSION.json'):
            src=root/marker
            if src.is_file():src.rename(legacy/marker)
        atomic_json(legacy/'FREEZE.json',old_freeze)
        atomic_json(frozen,freeze)
    else:
        assert old_freeze==freeze
else:atomic_json(frozen,freeze)
export('development-benchmark',paths('benchmark'))
prior_time=root/'legacy-original-matched-8p996ms'/'PILOT_ADMISSION.json'
elapsed=stage('pilot',40)
baseline_per_cell=read(prior_time)['measured_wall_seconds']/40 if prior_time.exists() else elapsed/40
remaining=sum(expected-len(paths(phase)) for phase,expected in [('validation',440),('test',2160),('feu',8)])
prediction=max(10,baseline_per_cell,elapsed/40)*remaining*1.18+420
admitted=prediction<deadline-time.time() and not (root/'BUDGET_STOP').exists()
atomic_json(root/'PILOT_ADMISSION.json',dict(admitted=admitted,pilot_cells=40,measured_wall_seconds=elapsed,
            remaining_cells=remaining,projected_seconds=prediction,remaining_lease_seconds=deadline-time.time()))
if not admitted:
    export('validation-pilot',paths('pilot'))
    raise SystemExit('measured budget gate')
stage('validation',440)
export('validation-supplement',paths('pilot')+paths('validation'))
stage('feu',8)
export('validation-feu',paths('feu'))
stage('test',2160)
export('historical-test-supplement',paths('test'))
atomic_json(root/'SUPPLEMENT_COMPLETE.json',dict(validation=480,test=2160,feu=8,benchmark=108))
