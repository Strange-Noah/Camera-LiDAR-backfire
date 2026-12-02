"""Render the controlled diagnostic report from verified numerical outcomes."""
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); data=json.loads((root/'projection-summary.json').read_bytes())
p=data['checkpoint_audit']
lines=['# Phase III · Effective-feature gradients and projection','',
'## Feasible R descent','',
'For the W0 objective, write R(w) = ||P(w − wOracle)||² / d for fixed response matrix P and response dimension d. The box and total-mass constraints define a convex feasible set, and wOracle is feasible. Hence w(α) = (1 − α)w + αwOracle remains feasible on [0, 1]. Its residual is (1 − α)P(w − wOracle), so R(w(α)) = (1 − α)²R(w). The feasible derivative at α = 0 is −2R(w). Any positive-R collapsed weights therefore admit arbitrarily small strict feasible descent in W0. A zero neural score gradient can still occur when the hard projection Jacobian confines the gradient to its current face. This proof applies to Wv when wOracle also belongs to Wv.','',
f"The archived pilot verifies {data['segments_evaluated']} interpolation evaluations. Maximum absolute discrepancy is {data['max_segment_absolute_error']:.3g}.",'',
'## Checkpoint audit','',
'The audit uses objective-identical evaluation for N0, N1-medium and N2 on the same three original Stage S Train pilot trajectories. The fixed Stage S frame subset retains all pre-projection scores, weights, weight gradients and score gradients in feature order. The 40-frame backward at each checkpoint measures the correspondence between per-frame score gradients and the actual aggregate parameter gradient. V_GT is derived from the true signed response matrix for analysis. The projection mask used in Wv controls is V_obs, computed independently from the current observable pose.','',
'| Architecture | Group | At w=0 | At w=4 | Interior | Median score/weight gradient L2 | Nonzero weight gradient → zero score gradient |',
'|---|---|---:|---:|---:|---:|---:|']
for a,x in p.items():
    for label,g in x['groups'].items():
        ratio=g['median_score_to_weight_l2']
        ratio_text='—' if ratio is None else f'{ratio:.4g}'
        lines.append(f"| {a} | {label} | {g['at_zero']:.2%} | {g['at_four']:.2%} | {g['interior']:.2%} | {ratio_text} | {g['nonzero_weight_but_zero_score_frames']}/{g['nonzero_weight_gradient_frames']} |")
lines.extend(['','| Architecture | Zero score-gradient frames | Zero complete-trajectory parameter gradients |','|---|---:|---:|'])
for a,x in p.items():
    lines.append(f"| {a} | {x['zero_score_gradient_frames']}/120 | {x['zero_track_parameter_gradient']}/3 |")
lines.extend(['','The ratio is defined on frames with positive weight-gradient norm. A projection can remove bound gradients and the free-set mass-normal component. For a subgroup, the reported ratio also reflects centering with points outside that subgroup. This audit recomputes fixed-checkpoint gradients. Historical formal zero-gradient updates are separately listed by their committed update ordinal in the gate receipt.','','## N2 controlled diagnostics',''])
g=data['gate']
for x in g['matched']:
    lines.append(f"- Matched epoch {x['epoch']} contains {x['flat']}/960 flat held-out Validation frames, {x['zero_mass']}/960 zero-effective-mass frames and {len(x['zero_updates'])}/84 zero-gradient training updates.")
if data['controlled_diagnostics']:
    lines+=['','All cells use the original three single-frame cases and one five-frame case, the same seeded initialization, Xnew, Oracle response target, AdamW at 0.001 and exactly 100 updates. This mechanism probe uses smooth temperature 1 and observable floor β=0.5. The two arms with Wv retain the exact same teacher response target for comparability. A teacher can be infeasible as a weight vector in Wv, and the receipt counts this condition. Stage V retains its own frozen temperature trajectory and teacher rules.','',
            '| Feasible set / projection | Final R | True held-out hard min | True held-out normalized strength | Effective score-grad L2 | Final true-effective mass | Binding floor frames |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for a,v in data['controlled_diagnostics'].items():
        lines.append(f"| {a} | {v['R']:.5g} | {v['held_out_hard_minimum']:.5g} | {v['held_out_response_strength']:.5g} | {v['true_effective_score_gradient_l2']:.5g} | {v['true_effective_mass']:.5g} | {v['final_binding_observable_floors']}/8 |")
    lines+=['','Each condition averages the four cases equally. The five-frame case averages its frames before the condition mean. The control is a fixed Train mechanism study. Stage V admission follows the completed formal matching, the selected direct architecture and available budget.']
lines+=['','## N3 interpretation','',
        'N3 predicts each feature response independently and couples the responses in a whole-frame explicit solver. Its measured limitations characterize that mechanism. Whole-frame context during response prediction is a distinct question outside the frozen architecture matrix.','',
        '[Statistics and case-level results](results/real-execution/projection-audit/projection-summary.json) · [Raw checkpoint audit](results/real-execution/projection-audit/checkpoint-audit.json) · [All feature-level scores, weights and gradients](results/real-execution/projection-audit/pilot-feature-vectors.jsonl.gz) · [Diagnostic code](deploy/projection_audit.py) · [Formal training admission](A_II_FORMAL_ADMISSION.md)','']
(root/'A_II_PROJECTION_AUDIT.md').write_text('\n'.join(lines))
