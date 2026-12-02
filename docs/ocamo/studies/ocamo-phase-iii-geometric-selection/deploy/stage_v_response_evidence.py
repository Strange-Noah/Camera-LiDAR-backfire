"""Extract per-frame Wv-R bounds from the accepted A-I capsules."""
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

directory = Path(sys.argv[1])
output = Path(sys.argv[2])
tolerance = 1e-7

def load(name, link_key):
    path = directory / (name + '.jsonl.gz')
    items = {}
    with gzip.open(path,'rt') as stream:
        next(stream)
        for line in stream:
            row = json.loads(line)
            keys = row[link_key].split('/')
            uid = (int(keys[-3]), int(keys[-2]))
            assert uid not in items
            items[uid] = row
    return items

core = load('core','original_relative_path')
train = load('effective','original_relative_path')
original = load('validation','original_relative_path')
validation = load('tradeoff-continuation','receipt')
assert core.keys() == train.keys() and len(train)==480
assert original.keys() == validation.keys() and len(validation)==960
rows = []
for name, capsule, reference in [('train_pilot',train,core),('validation',validation,original)]:
    for (track,frame),row in sorted(capsule.items()):
        base = reference[track,frame]
        mass = base['result']['probes']['Oracle']['observable_mass']
        if name == 'train_pilot':
            assert row['result']['frame_identity']==base['result']['frame_identity']
            data = row['result']['constrained']['observable-0.5']
            certificate, floor = data['qp'], data['floor']
            source = row['original_sha256']
            weights = row['result']['weight_sha256']
        else:
            data = row['data']
            assert data['source_checkpoint_sha256']==base['original_sha256']
            certificate, floor = data['certificates']['Wv-R'], None
            source = row['sha256']
            weights = data['weights_sha256']
        low, high, gap = (certificate[k] for k in ('lower','upper','gap'))
        assert 0<=low<=high+1e-10 and abs(gap-(high-low))<=1e-10
        assert certificate['raw_residual']<=tolerance
        rows.append(dict(split=name,track=track,frame=frame,oracle_observable_mass=mass,floor=floor,
            oracle_vector_feasible=(mass>=floor-tolerance) if floor is not None else None,
            lower=low,feasible_response_mse=high,gap=gap,certificate_status=certificate['status'],
            feasibility_residual=certificate['raw_residual'],
            source_receipt_sha256=source,weights_sha256=weights))

def stats(v):
    z=sorted(v)
    return dict(median=median(z),maximum=z[-1],p95=z[int(.95*(len(z)-1))])
def summarize(group):
    return dict(frames=len(group),oracle_vector_feasible=sum(r['oracle_vector_feasible'] is True for r in group),
        oracle_vector_infeasible=sum(r['oracle_vector_feasible'] is False for r in group),
        oracle_vector_unclassified=sum(r['oracle_vector_feasible'] is None for r in group),
        positive_lower_bound_over_tolerance=sum(r['lower']>tolerance for r in group),
        feasible_witness_mse_within_tolerance=sum(r['feasible_response_mse']<=tolerance for r in group),
        iteration_cap=sum(r['certificate_status']=='ITERATION_CAP' for r in group),
        lower=stats(r['lower'] for r in group),upper=stats(r['feasible_response_mse'] for r in group),gap=stats(r['gap'] for r in group))
summary={name:summarize([r for r in rows if r['split']==name]) for name in ('train_pilot','validation')}
output.write_text(json.dumps(dict(mse_tolerance=tolerance,summary=summary,frames=rows),indent=2,allow_nan=False)+'\n')
print(json.dumps(summary,indent=2))
