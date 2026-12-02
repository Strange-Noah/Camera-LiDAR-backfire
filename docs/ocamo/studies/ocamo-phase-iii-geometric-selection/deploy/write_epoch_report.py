"""Build the first matched epoch acceptance report from verified receipts."""
import json,sys,math
from pathlib import Path
from datetime import datetime,timezone
root=Path(sys.argv[1])
data=json.loads((root/'matched-epoch-01.json').read_bytes())
n3=json.loads((root/'n3-response-validation.json').read_bytes())
charges=json.loads((root/'first-epoch-billing.json').read_bytes())
arms=data['architectures']
rate=.112778
warm_train=sum(a['warm_train']['elapsed_with_checkpoints_s'] for a in arms.values())
val_rest=sum(a['validation']['seconds'] for k,a in arms.items() if k!='N0')
cold_start=arms['N0']['validation']['seconds']
actual_start=charges['lease_start']
base_elapsed=charges['first_epoch_complete_at']-actual_start
# N0's first full validation is cold. Use a warm observed arm for a central estimate.
warm_val_est=json.loads((root/'warm-n0-val.json').read_bytes())['warm_n0_val_seconds']
central_round=warm_train+val_rest+warm_val_est
conservative_round=warm_train+val_rest+cold_start
overall_lo=base_elapsed+29*central_round
overall_hi=base_elapsed+29*conservative_round
training_time=charges['lease_end']-240-actual_start
lease_lo=min(30,1+math.floor((training_time-base_elapsed)/conservative_round))
lease_hi=min(30,1+math.floor((training_time-base_elapsed)/central_round))
beyond=[max(0,v-training_time)*rate/3600 for v in (overall_lo,overall_hi)]
def when(n):
    return datetime.fromtimestamp(n,timezone.utc).astimezone().strftime('%m-%d %H:%M')
line=[
'# Phase III · First matched formal architecture epoch','',
'All four architectures completed 84 ordered train updates, 24 Validation trajectories, and 960 Validation frames. Checkpoint SHA-256 values match the durable per-architecture acceptance receipts. N0 first populated the shared input cache. Its full warm measurements come from epoch 2. The other arms measured epoch 1 after the cache was populated. Timing includes checkpoint writes between track updates. Validation elapsed starts at the final training receipt.','',
'| Architecture | Warm train epoch (s) | Tracks/min | Loader median / P95 (s) | Full Validation (s) | Validation cache |',
'|---|---:|---:|---:|---:|---|']
for arm,row in arms.items():
    t=row['warm_train'];v=row['validation']
    line.append(f"| {arm} | {t['elapsed_with_checkpoints_s']:.1f} | {t['tracks_per_minute']:.2f} | {t['loader_median_s']:.3f} / {t['loader_p95_s']:.3f} | {v['seconds']:.1f} | {v['cache']} |")
coverage=data['coverage']
line+=['',f"Cache identity validation passed {sum(r['verified'] for r in coverage['train'])}/84 Train keys and {sum(r['verified'] for r in coverage['validation'])}/24 Validation keys. Each entry contains all 40 frames. Train entries occupy {sum(r['bytes'] for r in coverage['train'])/1e9:.2f} GB. The warm timing population includes all 84 distinct Train ordinals per architecture.",'',
'## Direct weight learning','',
'| Architecture | R loss first → last 21 | True hard minimum first → last 21 | Saturation first → last 21 | Gradient L2 first → last 21 | Validation signed strength |',
'|---|---:|---:|---:|---:|---:|']
def ends(row,k,scale=1,digits=4):
    d=row[k];return ' → '.join(f"{scale*d[n]:.{digits}f}" for n in ('first_21_mean','last_21_mean'))
for name in ('N0','N1-medium','N2'):
    a=arms[name];x=a['metrics_epoch1']
    line.append(f"| {name} | {ends(x,'loss')} | {ends(x,'frame_mean_hard_minimum')} | {ends(x,'projection_saturated_fraction',100,2)}% | {ends(x,'gradient_l2')} | {a['validation']['held_out']['mean_abs_signed_loss']:.6g} |")
line.extend(['','| Architecture | Updates with exactly zero gradient | Validation frames with zero effective mass | Validation flat frames |',
             '|---|---:|---:|---:|'])
for name in ('N0','N1-medium','N2'):
    a=arms[name]
    line.append(f"| {name} | {a['training_zero_gradient_count']}/84 | {a['validation_zero_true_effective_mass_frames']}/960 | {a['validation_flat_frames']}/960 |")
line += ['', 'N2 decreases R from 0.04870 to 0.04293 and its training hard minimum approaches zero. The Validation checkpoint has 936 flat frames and 923 frames with zero true-effective mass. Its mean held-out signed strength is 6.07e-7, versus 2.92e-3 for N0. This establishes response collapse for the epoch-1 N2 checkpoint even though total mass remains valid. N2 records 33 zero-gradient updates and its last-21 mean gradient is 5.29e-5. N1-medium has seven zero-gradient updates and its Validation checkpoint retains responsive weights across the full population.']
line+=['','Signed strength is the mean absolute frozen signed loss change on Validation. The current formal worker retains this strength for each Validation frame. Per-update training strength is unavailable for the already accepted run. The recovery worker can add that detached statistic prospectively, alongside true-effective mass and N3 odd/even prediction MSE. Earlier training values remain absent. The first/last 21 summaries compare different tracks in a shared order. The raw series and within-epoch correlations support descriptive comparisons and do not isolate a causal saturation effect.','',
'For the Stage S free weights in W0, assigning the continuous teacher weights gives exactly zero R loss and R is nonnegative. The 500-step free fit remains a finite optimization result. N0, N1-medium and N2 differ in representation and in optimization dynamics. Matched updates, observed gradients, the free-parameter reference and the later accepted checkpoints help diagnose those effects. A single epoch cannot isolate architecture ceilings or establish convergence.','',
'## N3 response, solver and true geometry','']
a=arms['N3'];g=a['predicted_space_gap'];v=a['validation']
line += [
 f"Full Validation inference on the hash-verified N3 checkpoint gives odd RMSE {n3['odd_rmse']:.6g}, even RMSE {n3['even_rmse']:.6g}, sign accuracy {n3['sign_accuracy']:.4%} and frame-balanced prediction MSE {n3['frame_balanced_loss']:.6g}.",
 f"The 16-step predicted-space solver gap has median {g['p50']:.6g} and P95 {g['p95']:.6g}. On the true response, held-out hard minimum is {v['held_out']['hard_minimum']:.6g}, mean absolute signed strength is {v['held_out']['mean_abs_signed_loss']:.6g}, and signed correctness is {v['held_out']['correct']:.3%}. The solver gap pertains to the predicted response matrix. Oracle teacher quality is measured by the independent shared-bank SO(3) evidence.",'',
 '## Runtime and continuation','',
 f"At USD {rate:.6f}/h including the temporary disk estimate, the Stage A 30-epoch forecast is {overall_lo/3600:.2f}–{overall_hi/3600:.2f} Pod-hours or USD {overall_lo*rate/3600:.3f}–{overall_hi*rate/3600:.3f}. The range uses the realized first epoch plus 29 measured warm rounds, using the observed 34-second N0 epoch-2 hot Validation for the point forecast and replaying its 434-second cold-start cost in each round for a stress scenario. The N3 inference check was armed after warm training, so it could overlap the epoch-2 Validation window. Completion at the current rates is forecast for {when(actual_start+overall_lo)}–{when(actual_start+overall_hi)} Beijing if the necessary authorized lease time is available. This point-in-time forecast excludes later shared-bank scoring, seed runs, and Stage V/X; their measured rates depend on accepted Stage A results.",
 f"The current working lease projects {lease_lo}–{lease_hi} complete matched epochs at these rates. Remaining compute after that lease is estimated at USD {beyond[0]:.3f}–{beyond[1]:.3f}. The estimate assumes preserved warm cache and optimizer checkpoints.",
 'The current run continues with its approved deadline and independent guard. Each accepted result retains a durable checkpoint and all four arms advance in matched epoch order. Stage V begins after the frozen Stage A selection and reuses W0 + hard projection. Stage X compares Xphysics and Xnew after the architecture, projection and feasible set are selected. Early training results create no additional cells.','',
 '[Raw matched epoch and hot timings](results/real-execution/matched-epoch-01-index.json) · [Runtime and correlation table](results/real-execution/matched-epoch-01.json) · [N3 full response validation](results/real-execution/n3-response-validation.json) · [Direct training curves](results/real-execution/matched-epoch-direct-curves.png) · [N3 training curve](results/real-execution/matched-epoch-n3-prediction.png) · [Recovery](A_II_FORMAL_ADMISSION.md)','']
report= root/'A_II_FIRST_MATCHED_EPOCH.md'
report.write_text('\n'.join(line))
print(json.dumps(dict(stable_rate_usd_hour=rate,central_warm_round_s=central_round,conservative_warm_round_s=conservative_round,
    stage_a_hours=[overall_lo/3600,overall_hi/3600],stage_a_usd=[overall_lo*rate/3600,overall_hi*rate/3600],lease_matched_epochs=[lease_lo,lease_hi],beyond_lease_usd=beyond)))
