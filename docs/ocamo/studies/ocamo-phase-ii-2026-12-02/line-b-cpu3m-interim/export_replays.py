"""Read accepted CPU3M receipts deterministically; stream only release-safe scientific values."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
phase = sys.argv[2]
queue = json.loads((root / 'B_FINAL_QUEUE_STATUS.json').read_bytes())
entry = queue[phase]
assert entry['counts'] == {'accepted': entry['expected']}
freeze_path = root / 'B2_PRETEST_FREEZE.json'
plan_path = root / f'B_FINAL_PLAN_{phase}.json'
freeze = json.loads(freeze_path.read_bytes())
plan_raw = plan_path.read_bytes()
plan = json.loads(plan_raw)
assert freeze['hardware']==queue['hardware'] and freeze['alternate_hardware'] is True
if phase == 'test':
    assert sha256(plan_raw).hexdigest() == freeze['test_plan_sha256']
progress = {}
for file in sorted(root.glob(f'B_FAIR_{phase}_PROGRESS_*.json')):
    rows = json.loads(file.read_bytes())
    assert not (progress.keys() & rows.keys())
    progress.update(rows)
assert len(progress)==entry['expected']
safe_fields = (
    'observation', 'available_time', 'observation_time', 'start_time', 'finish_time', 'candidate',
    'output_time', 'output_latency', 'fresh_output', 'slot_allowance', 'deadline_miss', 'slot_overrun',
    'worker_cpu_seconds', 'frame_evaluations', 'derivative_frames', 'intra_frame_steps',
    'quota_boundary', 'logical_FEU', 'physical_FEU', 'support_observations',
    'raee_preparations', 'raee_fallbacks', 'optimizer_updates'
)
aggregates = Counter()
scenes = {}
with gzip.GzipFile(fileobj=sys.stdout.buffer, mode='wb', mtime=0, compresslevel=3) as stream:
    def write(row):
        stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False).encode() + b'\n')
    write(dict(record_type='header', phase=phase, hardware=freeze['hardware'], plan=plan,
               plan_sha256=sha256(plan_raw).hexdigest(), population_sha256=freeze['population_sha256'],
               count=len(progress), frame_trace_fields=safe_fields,
               scene_assignment='anonymous ordinals stable within this export'))
    for key,state in sorted(progress.items()):
        partition,ordinal,method,slot = key.split('/')
        assert state['status']=='accepted'
        assert any(method in r['arms'] and slot==f"alpha-{r['alpha']:g}" for r in plan['matrix'])
        path=root/'line-b-fair'/partition/f'{int(ordinal):03}'/f'{method}-{slot}'/'checkpoint.json'
        receipt=path.read_bytes()
        result=json.loads(receipt)['state']
        assert result['status']=='accepted'
        row=result['output']
        assert row['hardware']==freeze['hardware'] and len(row['trace'])==len(row['so3_error'])==40
        scene=scenes.setdefault(row['scene'],len(scenes))
        write(dict(partition=partition, track_ordinal=int(ordinal), scene_ordinal=scene,
                   method=method, slot=slot, checkpoint_sha256=sha256(receipt).hexdigest(),
                   metrics={k:row[k] for k in ('so3_error','stable_calibration','final_so3_error','right_censored',
                                                 'next_arrival_misses','slot_overruns','quota_boundaries',
                                                 'prep_seconds_outside_kernel')},
                   trace=[{k:obs[k] for k in safe_fields if k in obs} for obs in row['trace']]))
        aggregates[partition,method,slot]+=1
    expected={'test':108} if phase=='test' else {'train':84,'validation':24}
    assert aggregates==Counter({(partition,method,f"alpha-{item['alpha']:g}"):n for partition,n in expected.items()
                               for item in plan['matrix'] for method in item['arms']})
