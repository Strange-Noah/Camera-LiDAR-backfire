# Unified short-sequence benchmark

[Completed execution and results](UNIFIED_SHORT_RESULTS.md) supersede the historical preparation/blocker status below.

2026-11-16 preparation checkpoint. Real CARLA/nuScenes comparisons and new training checkpoints await remote execution. The current CPU session is authorized, with account funding blocking resume.

## Frozen common protocol

Use exactly 40 consecutive genuine observations and one persistent camera-local isotropic Gaussian rotation per trajectory. Initial camera-to-LiDAR rotation is R_clean Exp(omega), with unchanged translation. Correction is right multiplication by Exp(theta). Error is the geodesic angle of Exp(omega) Exp(theta). Sigma is per axis. Preserve the existing SHA-256 scene/camera/seed-derived normal vectors, seeds 0 and 1, at sigma 0.5°, 1°, 2°, 3°, 4°, 5°. Larger sigma scales the same vector. Record recovery ratio final/initial, absolute reduction, relative reduction, residual bands 0.1°/0.25°/0.5°/1°, accepted count, valid updates, and no-update outcomes.

Use the previous three Gate A scenes as the development benchmark and the previous three held-out Gate A scenes as final evaluation. These populations are scene-disjoint but both appeared in historical work. A newly untouched final population is not claimed. Take the first 40 stored pairs from each frozen inventory, including only the first 40 of the earlier 41-frame scene. Timestamps come from sample_data. The CARLA comparison uses its existing frames 001–040, with the exact perturbation vectors of each matching nuScenes trajectory. CARLA therefore shares 40 sensor observations across perturbation trials, and those trials are correlated. It performs no cycling within a trajectory. Physical CARLA acquisition time remains unavailable unless original timestamps exist.

Dynamic support and the unnormalized negative Gaussian sum with bandwidth 9 px and k=10 remain fixed. Burn-in and update mechanics remain those of each implementation. CARLA uses the official Python SGDSchaul with a projection callback to express the shared camera-local right-correction family, rather than the demonstration's rotating-LiDAR-point family. This wrapper is an explicit geometric adaptation. nuScenes uses the existing reconstruction. Each run saves the same protocol file. The earlier 1,500-observation cumulative-drift CARLA run has a different protocol and is excluded from the direct recovery comparison.

## Checkpoints and actual data capacity

The verified C0 has 1,440 training frames from 90 scenes. Freeze its existing model and threshold. The previous actual-file audit gives 3,609 paired keyframes in these same training scenes. The next available checkpoint can therefore add at most 2,169 unique frames to C0. The implementation retains C0 rows and appends only camera tokens absent from C0. Validation remains its fixed 30 scenes / 480 frames. Classifier testing remains its fixed separate 30 scenes / 480 frames. All six online benchmark scenes remain excluded.

| Requested total | Additional genuine training frames needed beyond the audited 3,609 |
|---|---:|
| 5,000 | 1,391 |
| 10,000 | 6,391 |
| 20,000 | 16,391 |
| 45,000 | 41,391 |

Capacity outside these audited roots is unverified. Other classifier partitions cannot become training data under this protocol. More observations require additional genuine training sequences or available higher-frequency paired files, with metadata and actual files both verified. No duplicate frames count toward a checkpoint.

Keep the existing 42 features, label sweeps, 100-round binary LogitBoost with regression stumps, deterministic tree splitting, and 40% validation score-quantile threshold procedure. Save each model and configuration. Select a checkpoint by fixed validation balanced accuracy, with larger training count breaking a tie. Online development trajectories do not select the model. At each available checkpoint, use the same 40-observation development sequences with preselection on and off. Evaluate the selected checkpoint on final sequences for the CARLA comparison and noise curve.

## Focused logic conformance

| Component | Official Python / MATLAB | nuScenes and shared driver | Status |
|---|---|---|---|
| Core tracking modules | Gaussian correlation and Schaul adaptive tracking | Retained as existing implementations | Matched at method level |
| Inputs / coordinates | CARLA fixed extrinsic; demo rotates points | Recorded poses/intrinsics, centered camera-local right correction | Adapted |
| LiDAR features | Python CARLA omits intensity; MATLAB branch disabled for simulator | nuScenes ring-wise range, intensity and gap features | Adapted |
| Image edges | Python multi-channel fixed Canny; MATLAB grayscale automatic Canny | nuScenes grayscale fixed Canny; CARLA retains Python image feature path | Adapted |
| Projection / support | Positive depth and image bounds per candidate | Dynamic bounds with each real camera intrinsic | Matched structure, adapted constants |
| Gaussian scaling | Python unnormalized sum; MATLAB divides by corner and edge counts | Uses Python/paper sum | Matched to Python, adapted relative to MATLAB |
| Optimizer | Python sums first burn-in batch; MATLAB averages; epsilon differs | nuScenes retains MATLAB-style averaging; shared CARLA retains official Python | Adapted |
| Rejection | Public demo has no frame preselector | Rejection holds all state and burn-in counters | Reconstructed interface |
| Preselection feature / label / classifier assets | Paper specifies method, public inference tree lacks model/training assets | Existing 42-D features, auto labels and LogitBoost stumps | Reconstructed; exact author model unverified |

No confirmed major logic error was established by this focused source review. The coordinate callback and frame budgeting need real-data execution. Existing nine unit checks still pass. The new driver has only been prepared locally.

## Reproduction

Use the existing CPU environment, official source and volume. BENCH is the archived inventory at
`/workspace/results/ocamo/2026-11-09-full-method-gate-a/inventory-check/inventory.json`.
C0 records and classifier are in the 2026-11-13 preselection-streamed run directory.

```sh
P=/workspace/staging/ocamo/venv-cpu/bin/python
U=/workspace/staging/ocamo/official
D=/workspace/datasets/nuscenes-validation
$P -B ocamo/full_method/scale_checkpoints.py --roots "$D" /workspace/datasets/nuscenes /workspace/datasets/nuscenes-trainval-smoke --audit "$C0/audit.json" --cached-labels "$C0/labels.json" --cached-classifier "$C0/classifier.json" --output "$OUT/checkpoints"
$P -B ocamo/full_method/short_benchmark.py --inventory "$BENCH" --dataset nuscenes --dataroot "$D" --phase checkpoint --split development --output "$OUT/C0-off"
$P -B ocamo/full_method/short_benchmark.py --inventory "$BENCH" --dataset nuscenes --dataroot "$D" --model "$OUT/checkpoints/C0-model.json" --phase checkpoint --split development --output "$OUT/C0-on"
# Repeat the same on/off development commands for each available model.
$P -B ocamo/full_method/short_benchmark.py --inventory "$BENCH" --dataset carla --upstream "$U" --split final --output "$OUT/carla-final"
$P -B ocamo/full_method/short_benchmark.py --inventory "$BENCH" --dataset nuscenes --dataroot "$D" --model "$SELECTED" --phase noise --split final --output "$OUT/noise-on"
# Repeat final comparison and noise commands without --model for the off arm.
```

Save outputs to fresh directories. Plot checkpoint validation metrics aligned with online recovery, compare initial/final CARLA and nuScenes errors, then plot initial-final scatter, sigma-recovery curves and residual-band rates from the frozen noise runs. New curves remain unexecuted at this checkpoint.

## Resources

The previous CPU session ended on 2026-11-13. On 2026-11-16 the user explicitly authorized the new execution, using the same 2 vCPU / 4 GB Pod for at most 90 minutes and at most $0.09 compute at the last verified $0.06/hour rate, excluding existing storage. The resource read confirmed the current rate and EXITED status. No new large data is required for the attainable checkpoint, matched CARLA comparison or planned small noise grid.

This new protocol supersedes earlier documentary prohibitions on high-sigma experiments and the previous 20-post-burn-update requirement. The user's current phase order and resource authorization determine execution.


## Available C0 results under exactly40 observations

The local 2026-11-13 trajectory cache allows an exact first40 prefix for C0.
The 41-frame scene is truncated at observed-frame40. No estimator was rerun.
The model, geometry, support and perturbation conventions match C0. Treat this
as a cached baseline pending the new driver's remote execution.

| Population / preselection | Improved / degraded / no updates | Mean final error | Mean / median final-initial ratio | Accepted / updates |
|---|---|---:|---:|---:|
| Development / Off | 4 / 2 / 0 | 0.476650° | 0.942491 / 0.699012 | 240 / 180 |
| Development / On | 2 / 2 / 2 | 0.575268° | 1.109618 / 1.000000 | 151 / 96 |
| Final / Off | 5 / 1 / 0 | 0.559031° | 0.832421 / 0.799479 | 240 / 180 |
| Final / On | 3 / 3 / 0 | 0.579978° | 0.892740 / 0.981817 | 162 / 102 |

C0's fixed validation set has accuracy62.08%, balanced accuracy70.50%,
precision41.67%, recall89.55%, and40% rejection. Its confusion matrix is
TP120/TN178/FP168/FN14. The majority-class accuracy is72.08%. These threshold
validation scores accompany the cached online result, with independent prior
classifier test metrics retained in PRESELECTION_STUDY.md.

[Exact prefix rows](unified/C0-cached-40-observations.csv) ·
[C0 validation and recovery summary](unified/C0-cached-summary.json).

## Current execution blocker

Runpod rejected two authorized attempts to resume the original Pod with HTTP402.
The returned reason was that the balance is too low to resume and funds must
be added to the account. A subsequent independent resource read confirmed EXITED.
The unused session guard was disabled after that read. The new experiments
incurred no compute runtime. Existing storage billing is separate.

The 90-minute/$0.09 compute authorization remains recorded for this task.
Account funding is the remaining prerequisite. C1+, matched fixed-error CARLA
recovery and high-noise curves remain unexecuted. All new artifacts remain local
and unpublished.
