"""Build paired, equally case-weighted summaries from a frozen recovery audit."""
import hashlib,json,sys
from pathlib import Path
from statistics import mean,median

root=Path(sys.argv[1])
def read(name):
    return json.loads((root/name).read_bytes())
for n,d in read('readback-sha256.json').items():
    assert hashlib.sha256((root/n).read_bytes()).hexdigest()==d,n
protocol=read('protocol.json')
assert read('DONE.json')['cells']==16
baseline=[read(f'mapping-{i:02}.json') for i in range(4)]
assert [len(c) for c in baseline]==[1,1,1,5]
rows=[x for c in baseline for x in c]
def metric(row):
    return {k:row[k] for k in ('reactivation_fraction','true_effective_mass','true_effective_mass_share',
        'true_score_gradient_l2','R','construction_hard_minimum','held_out_hard_minimum','held_out_strength',
        'held_out_correct','held_out_unresolved','teacher_feasible')}
def means(rows):
    return {k:mean(v) if (v:=[r[k] for r in rows if r[k] is not None]) else None for k in rows[0]}
controls={}
for arm in protocol['conditions']:
    blocks=[read(f'case-{i:02}-{arm}.json') for i in range(4)]
    assert all(len(b['trace'])==101 and b['updates']==100 for b in blocks)
    times=[0,10,50,100]
    cases={str(b['case']):{str(t):means([metric(f) for f in b['trace'][t]['frames']]) for t in times} for b in blocks}
    controls[arm]={'case_metrics':cases,
        'case_weighted':{str(t):means([r[str(t)] for r in cases.values()]) for t in times},
        'teacher_infeasible_frame_instances':sum(not f['teacher_feasible'] for b in blocks for f in b['trace'][0]['frames']),
        'zero_parameter_gradient_updates_by_case':[sum(t['parameter_gradient_l2']==0 for t in b['trace'][:100]) for b in blocks]}
paired={}
for arm in controls:
    ref=controls['W0-hard']['case_metrics']
    other=controls[arm]['case_metrics']
    paired[arm]={k:[other[c]['100'][k]-ref[c]['100'][k] if None not in (other[c]['100'][k],ref[c]['100'][k]) else None for c in other]
        for k in ('R','held_out_hard_minimum','held_out_strength','held_out_correct','reactivation_fraction')}
mapping={}
for n,i in [('0.1/L',0),('1/L',1)]:
    data=[r['mapping'][i] for r in rows if len(r['mapping'])>i]
    zero=[r for r in data if r['score_gradient_l2']==0]
    mapping[n]={'frames':len(data),'exact_zero_score_gradient_frames':len(zero),
          'zero_score_and_nonzero_mapping':sum(r['l2']>1e-10 for r in zero),
          'strict_r_decrease_among_zero_score':sum(r['R_after']<r['R_before']-1e-12 for r in zero),
          'median_mapping_l2':median(r['l2'] for r in data),
          'median_R_before':median(r['R_before'] for r in data),
          'median_R_after':median(r['R_after'] for r in data),
          'newly_active_true_feature_instances':sum(r['newly_active_true'] for r in data)}
result={'baseline':means([means([metric(r['baseline']) for r in c]) for c in baseline]),
        'mapping':mapping,'controls':controls,'final_paired_delta_vs_W0_hard':paired}
print(json.dumps(result,indent=2,allow_nan=False))
