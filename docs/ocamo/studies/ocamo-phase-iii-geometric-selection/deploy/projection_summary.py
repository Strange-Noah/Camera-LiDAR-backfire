"""Summarize frozen-pilot observations without turning them into a formal selection."""
from collections import defaultdict
from statistics import mean,median
from pathlib import Path
import json,sys

root=Path(sys.argv[1])
def read(n):
    return json.loads((root/n).read_bytes())
gate=read('gate.json')
audit=read('checkpoint-audit.json')
done=read('DONE.json')
direct={}
for arm in ('N0','N1-medium','N2'):
    rows=[x for x in audit['rows'] if x['architecture']==arm]
    assert len(rows)==3 and all(len(x['frames'])==40 for x in rows)
    frames=[f for x in rows for f in x['frames']]
    groups={}
    for k in ('all','true_effective','observable_effective'):
        eligible=[f['groups'][k] for f in frames]
        n=sum(x['count'] for x in eligible)
        weight_norm=[x['weight_gradient_l2'] for x in eligible]
        score_norm=[x['score_gradient_l2'] for x in eligible]
        ratios=[x['score_to_weight_gradient_ratio'] for x in eligible if x['score_to_weight_gradient_ratio'] is not None]
        groups[k]={'features':n,**{name:sum(x[name] for x in eligible)/n for name in ('at_zero','at_four','interior')},
                   'median_score_to_weight_l2':median(ratios) if ratios else None,
                   'nonzero_weight_gradient_frames':sum(a>0 for a in weight_norm),
                   'nonzero_weight_but_zero_score_frames':sum(a>0 and b==0 for a,b in zip(weight_norm,score_norm))}
    direct[arm]=dict(frames=len(frames),groups=groups,
        zero_score_gradient_frames=sum(x['zero_score_gradient_frames'] for x in rows),
        zero_track_parameter_gradient=sum(x['track_gradient_l2']==0 for x in rows),
        track_gradients=[{k:x[k] for k in ('pilot_ordinal','track_gradient_l2','zero_score_gradient_frames')} for x in rows])
curves=[]
for p in sorted(root.glob('control-*.json')):
    curves.append(read(p.name))
assert len(curves)==done['control_count']==(16 if gate['trigger'] else 0)
measures={}
for label in dict.fromkeys(r['condition'] for r in curves):
    rows=[x for x in curves if x['condition']==label]
    assert len(rows)==4 and all(r['updates']==100 and len(r['curve'])==101 for r in rows)
    end=[r['curve'][-1] for r in rows]
    field=lambda name:mean(mean(f[name] for f in x['frames']) for x in end)
    group=lambda k,name:mean(mean(f['groups'][k][name] for f in x['frames']) for x in end)
    measures[label]={'R':field('loss'),'true_hard_minimum':field('hard_minimum'),
                     'held_out_hard_minimum':field('held_out_hard_minimum'),'held_out_response_strength':field('held_out_strength'),
                     'true_effective_score_gradient_l2':group('true_effective','score_gradient_l2'),
                     'true_effective_mass':group('true_effective','mass'),
                     'mean_parameter_gradient_l2':mean(x['parameter_gradient_l2'] for x in end),
                     'final_binding_observable_floors':sum(f['observable_floor']>0 and
                         abs(f['observable_floor']-f['groups']['observable_effective']['mass'])<=1e-7 for u in end for f in u['frames']),
                     'teacher_below_observable_floor_frames':sum(f['teacher_observable_mass']+1e-7<f['observable_floor']
                         for u in end for f in u['frames']),
                     'case_zero_gradient_updates':{str(r['case']):sum(u['parameter_gradient_l2']==0 for u in r['curve'][0:100]) for r in rows},
                     'case_final':{str(r['case']):{
                       'R':mean(f['loss'] for f in u['frames']),
                       'held_min':mean(f['held_out_hard_minimum'] for f in u['frames']),
                       'held_strength':mean(f['held_out_strength'] for f in u['frames']),
                       'score_grad':mean(f['groups']['true_effective']['score_gradient_l2'] for f in u['frames'])}
                       for r,u in zip(rows,end)}}
contrasts={}
if measures:
    for target,control in [('W0-smooth','W0-hard'),('Wv-smooth','Wv-hard'),('Wv-hard','W0-hard'),('Wv-smooth','W0-smooth')]:
        cases={}
        for c,x in measures[target]['case_final'].items():
            cases[c]={k:x[k]-measures[control]['case_final'][c][k] for k in x}
        contrasts[target+' minus '+control]={'per_case':cases,
            'mean_delta':{k:mean(x[k] for x in cases.values()) for k in next(iter(cases.values()))}}
segments=[j for r in audit['rows'] for f in r['frames'] for j in f.get('oracle_segment',[])]
r={'epoch':audit['epoch'],'gate':gate,'segments_evaluated':len(segments),
   'max_segment_absolute_error':max(abs(x['R']-x['predicted_R']) for x in segments),
   'checkpoint_audit':direct,'controlled_diagnostics':measures,'paired_pilot_contrasts':contrasts}
print(json.dumps(r,indent=2,allow_nan=False))
