# Unified short-sequence benchmark — executed 2026-11-16

The available training checkpoints, matched CARLA/nuScenes comparison and all
six noise levels completed. [Frozen protocol and focused logic-conformance table](UNIFIED_SHORT_BENCHMARK.md)
define the reconstruction and its source differences. The following results use
40 consecutive genuine observations per trajectory, persistent camera-local
three-axis errors and seeds0/1. Preselection and support settings stay fixed
within each arm.

The base revision is85f489a840a65bacbbe139b9781fc062faac58e0. The
[17 verified executed source hashes](unified/executed/executed-source-sha256.txt)
identify the local follow-up code used remotely. Reports and execution code
remain local and unpublished. [Verification record](unified/executed/verification.json).

## Phase 1 — available training checkpoints

| Checkpoint | Training scenes | Frames | Unsuitable / suitable | Unique sensor files |
|---|---:|---:|---:|---:|
| C0 |90|1,440|1,001 /439|2,880|
| C_available |90|3,609|2,461 /1,148|7,218|

C0 is exactly the saved model from the previous study. The larger checkpoint
retains all C0 samples and adds2,169 unique observations in the same90 scenes.
It increases temporal coverage within scenes. It does not add independent scenes.
The validation population stays at30 separate scenes and480 frames
(346 unsuitable,134 suitable).

Both frozen models obtain the same validation confusion totals,
TP120/TN178/FP168/FN14, with accuracy62.08%, balanced accuracy70.50%,
precision41.67%, recall89.55% and40% rejection. Validation majority-class
accuracy is72.08%. Equal aggregate confusion does not imply identical individual
predictions. The model selection rule fixed before evaluation breaks a
validation balanced-accuracy tie in favor of more training frames, selecting
C_available.

The same three development scenes and two seeds give six trajectories per
condition. All start with mean initial error0.575351°.

| Condition | Mean final error | Mean / median final-initial ratio | Improved | No updates | Accepted / effective updates |
|---|---:|---:|---:|---:|---:|
| Preselection Off |0.476650°|0.942491 /0.699012|4/6|0/6|240 /180|
| C0 On |0.575268°|1.109618 /1.000000|2/6|2/6|151 /96|
| C_available On |0.548309°|1.065897 /1.000000|2/6|2/6|168 /108|

Increasing available training observations improves the preselected mean error
slightly but leaves both classification totals and online improvement counts
unchanged. The preselected arms still have fewer useful updates and higher
mean final error than Off on this development population. Held estimates are
counted separately from improvements. All final outcomes are retained.

[Aligned classification/recovery plot](unified/executed/checkpoint-scaling.png) ·
[Checkpoint configurations, counts and metrics](unified/executed/checkpoints.json) ·
[Exact sensor-file counts](unified/executed/sensor-file-counts.json) ·
[C0 file identities](unified/executed/C0-sensor-files.csv) ·
[Expanded file identities](unified/executed/C_available-sensor-files.csv).

The current training split has3,609 physically verified pairs. Reaching5,000
requires1,391 additional genuine training pairs. Reaching10,000,20,000 or45,000
requires6,391,16,391 or41,391 additional pairs. Validation/test frames were
not transferred into training. Metadata-only frames and duplicates did not
satisfy any checkpoint target. No C1–C4 result is claimed.
[Capacity record](unified/executed/capacity.json).

## Phase 2 — matched40-observation recovery

The three frozen final nuScenes scenes and seeds0/1 supply six perturbation
vectors. The CARLA driver applies those exact vectors to the existing first40
CARLA observations. Each condition starts at mean error0.809787°.
CARLA trials share those same40 sensor observations and therefore are correlated.

| Condition | Mean final error | Mean / median final-initial ratio | Improved | No updates | Accepted / effective updates |
|---|---:|---:|---:|---:|---:|
| Official Python core adapted to fixed-error CARLA |0.517754°|0.426711 /0.212228|5/6|0/6|240 /180|
| nuScenes Off |0.559031°|0.832421 /0.799479|5/6|0/6|240 /180|
| nuScenes selected C_available On |0.543035°|0.809183 /0.769686|5/6|0/6|209 /149|
| nuScenes C0 On, cached exact40 prefix |0.579978°|0.892740 /0.981817|3/6|0/6|162 /102|

The cached C0 comparison uses the same recorded observations and persistent
perturbations from2026-11-13. It was truncated to the first40 observations,
including the prior41-frame scene. It adds no new optimizer execution.
[Cached C0 rows](unified/C0-cached-40-observations.csv).

Recovery ratios are means of each trajectory's final/initial ratio. They differ
from the ratio of mean errors. Smaller ratios indicate greater relative recovery.
The CARLA and nuScenes final errors are similar in aggregate, while the CARLA
median ratio is substantially smaller. The shared observation and perturbation
budget does not remove sensor content and reconstruction differences.

The CARLA driver retains the official Python feature extraction and SGDSchaul
implementation. A projection callback adapts the Gaussian loss to the common
camera-local right-correction family and fixed translation. nuScenes retains
the existing grayscale Canny, per-ring intensity/range/gap extraction, real
intrinsics/ego poses and MATLAB-style averaged burn-in. These are substantive
differences for interpreting the comparison. The core comparison does not
establish equivalence to the unpublished original preselector.
[Matched / Adapted / Missing / Unverified source comparison](UNIFIED_SHORT_BENCHMARK.md#focused-logic-conformance).

nuScenes elapsed acquisition time comes from actual sample_data timestamps.
CARLA frame timestamps are absent from the example files, so its physical
duration is unverified. Only its40-observation budget is matched.

## Phase 3 — frozen higher-noise recovery

Dynamic support and the existing optimizer remain fixed. The Off arm is the
main baseline, with selected C_available On retained as a paired comparator.
Each sigma has the same three final scenes, two seeds and underlying standard
normal vectors. Actual initial angles across the full grid range0.379145° to
15.515371°. The sigma values below describe per-axis standard deviation.

| Sigma | Off mean final | On mean final | Off mean / median ratio | On mean / median ratio | Improved Off / On | Within1° Off / On |
|---:|---:|---:|---:|---:|---:|---:|
|0.5°|0.559031°|0.543035°|0.832421 /0.799479|0.809183 /0.769686|5/6 /5/6|6/6 /6/6|
|1°|0.961437°|0.962661°|0.613029 /0.589002|0.621660 /0.608148|6/6 /6/6|3/6 /3/6|
|2°|2.928182°|2.844741°|0.885711 /0.921452|0.854767 /0.882003|6/6 /5/6|0/6 /0/6|
|3°|4.292327°|4.434020°|0.874805 /0.934185|0.913575 /0.949678|5/6 /5/6|0/6 /0/6|
|4°|6.112369°|6.138123°|0.938021 /0.949924|0.943177 /0.947149|5/6 /5/6|0/6 /0/6|
|5°|7.704149°|7.969707°|0.942415 /0.975780|0.990162 /0.979088|5/6 /5/6|0/6 /0/6|

At sigma0.5°, both arms have one of six trajectories within0.5°.
No trajectories in either arm reach0.25° or0.1° at any noise level.
From sigma1° upward, none reaches0.5°. There are no zero-update noise
trajectories; Off has30 effective updates each, and On has17–30.
The complete per-trajectory table records accepted counts, absolute reductions,
relative reductions and outcomes. Residual-band rates are in the JSON summary.

Some high-noise trajectories improve by a small amount while retaining large
absolute error. Under this40-observation budget, all cases at sigma>=2° fail
to return within1°. This is the observed failure range for the declared
absolute band. It does not identify a universal asymptotic convergence boundary
from six correlated scene/seed trials per level. More severe noise does not
consistently improve calibration recovery in these results.

[Initial/final scatter](unified/executed/initial-final.png) ·
[Noise recovery curves](unified/executed/noise-recovery.png) ·
[All trajectory metrics](unified/executed/trajectories.csv) ·
[Summary and residual-band rates](unified/executed/summary.json).
The fraction-improved panel has a zoomed vertical axis; use its tick values
and the absolute-band rates together when interpreting recovery success.

## Execution evidence and limits

108 trajectories of40 observations executed, totaling4,320 observation
evaluations including paired data reuses. Every protocol JSON matches.
CARLA and nuScenes paired vectors match exactly. C0's model is unchanged.
The sigma0.5 comparison/noise repetition matches exactly in final error.
17 executed source files matched local SHA256 hashes. Both checkpoints'
actual sensor-file lists were verified on the persistent volume.

Raw trajectories, expanded labels and models remain at
`/workspace/results/ocamo/2026-11-16-unified-short`.
Local models, sensor manifests, figures and verification records accompany this
report. The new work is unpublished, following the GitHub read-only boundary.
The source base is85f489a840a65bacbbe139b9781fc062faac58e0 plus the recorded
follow-up file hashes. The local final revision containing this report supplies
the reproducible source checkpoint.

The initial resume attempts returned402 due to low balance. After the user
confirmed funding, the same CPU resumed with fresh deadline protection.
Completion was followed by stop and independent EXITED read-back. The volume
was retained. Elapsed upper bound758.68 seconds, estimated compute upper
$0.01265 at the read $0.06/hour rate, excluding existing storage and final
invoice reconciliation. [Cleanup record](unified/executed/cleanup.json).

The remaining resource limitation is training data beyond3,609 unique pairs in
the fixed split. The matched core comparison, attainable checkpoint comparison
and specified recovery curves are complete.
