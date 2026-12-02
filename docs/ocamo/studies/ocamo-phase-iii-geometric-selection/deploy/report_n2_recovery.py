"""Report the fixed-pilot recovery control and projected-gradient evidence."""
import json,sys
from pathlib import Path

p=Path(sys.argv[1]); s=json.loads((p/'summary.json').read_bytes())
m=s['mapping']['1/L']
lines=['# Phase III · Recovery from the collapsed N2 checkpoint','',
'All four conditions start from the SHA-256 verified N2 epoch-2 parameters. Each of the three single-frame cases and the five-frame case restarts a fresh AdamW optimizer with learning rate 0.001 and weight decay 0.01. All arms use the formal checkpoint normalization, Xnew, original Oracle response target, fixed frame order and 100 updates. The smooth temperature is 1 and Wv uses the observable floor β=0.5. The frozen formal experiments run independently.','',
f"At η=1/L, {m['zero_score_and_nonzero_mapping']}/{m['exact_zero_score_gradient_frames']} exact-zero score-gradient frame instances have nonzero weight-space projected-gradient mappings. All {m['strict_r_decrease_among_zero_score']} of these recorded strict R decrease. The same file includes η=0.1/L. Here L=2‖P‖₂²/d is the R gradient Lipschitz constant and the mapping uses the W0 projection in float64.",'',
'| Condition | Update | Reactivated true features | True weight mass share | True score gradient L2 | R | True hard min | Held-out hard min | Held-out abs. strength | Held-out correct |',
'|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for arm,a in s['controls'].items():
    for steps in ('0','100'):
        r=a['case_weighted'][steps]
        lines.append(f"| {arm} | {steps} | {r['reactivation_fraction']:.3%} | {r['true_effective_mass_share']:.3%} | {r['true_score_gradient_l2']:.6g} | {r['R']:.6g} | {r['construction_hard_minimum']:.6g} | {r['held_out_hard_minimum']:.6g} | {r['held_out_strength']:.6g} | {r['held_out_correct']:.3%} |")
lines+=['','Update 0 evaluates the new projection on the unchanged checkpoint scores. Reactivation is the fraction of true-effective features that had W0-hard checkpoint weight at or below 1e-9 and whose current weight exceeds 1e-9. Each case is equally weighted after averaging its frames. The raw traces preserve absolute masses and all per-frame measurements.','',
f"The original Oracle weight vector falls below the observable floor in {s['controls']['Wv-hard']['teacher_infeasible_frame_instances']}/8 frame instances. Both Wv conditions retain the same response target. This weight-vector feasibility check leaves open whether a different feasible vector can match that response.",'',
'The three single-frame cases and one five-frame case are fixed Train mechanism controls. Their held-out probes reuse the same frames with different probes. The results characterize recovery from this checkpoint and leave formal Stage V selection to its frozen evaluation.','',
'[Summary and paired contrasts](results/real-execution/n2-checkpoint-recovery/summary.json) · [All update curves](results/real-execution/n2-checkpoint-recovery/recovery-curves.png) · [Complete receipts](results/real-execution/n2-checkpoint-recovery/) · [Experiment source](deploy/n2_checkpoint_recovery.py)','']
(p/'A_II_N2_CHECKPOINT_RECOVERY.md').write_text('\n'.join(lines))
