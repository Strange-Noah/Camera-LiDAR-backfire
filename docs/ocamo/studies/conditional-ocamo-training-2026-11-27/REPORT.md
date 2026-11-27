# Conditional OCaMo formal training and evaluation

**Validation selected M2-G.** Its Test mean T40 jointly held-out wrong-descent fraction was **35.32%**, versus **36.48%** for Original and **0.05%** for the numerical teacher. Mean final Test error in the unchanged online tracker was **3.517°**, compared with **3.578°** Original. The online result is a reference and was excluded from selection.

## 1. Data preparation

The originally frozen 18+18 nuScenes scene split was respected. SHA-256 ordering split development into 14 training and four validation scenes. The common population was **84 training, 24 validation and 108 Test tracks**, with 336, 96 and 432 complete accepted prefixes. All 8,640 observations and 38,946,522 feature occurrences had the certified numerical oracle target at `δ=0.01°`. No objective dropped an interior observation. Preprocessing was fitted on 14,979,876 training feature occurrences. Observable descriptors and missingness masks are recorded separately from scene keys, targets and privileged fields. The compact local construction-only view covers training and validation, while the 43.20 GB original archive is unchanged. The independent cohort remains a frozen predictor-evaluation cohort previously studied in the Oracle work. CARLA remains a separate descriptive reference. The prior global-gate coverage finding is preserved under the user’s `PROCEED WITH LIMITATIONS` decision. [Scene split](scene-split.json) · [Association](association.json) · [Preprocessing](preprocessing.json) · [Historical gate](../conditional-ocamo-global-gate-2026-11-27/REPORT.md)

## 2. Model construction

M0 linear, M1 pointwise 64/32 ReLU and M2 Deep Sets 64/32 ReLU with mean pooling and a 32-wide decoder have 106, 8,961 and 11,041 parameters. All use the same per-frame projection to `[0,4]` with sum `N_t`. The projection uses bracketed Newton updates with bisection fallback. Stable free-set gradients subtract the free-set mean. Bound coordinates and the degenerate all-clamped case use zero gradient. The certified teacher extrema were -4.733e-08 and 4, the maximum absolute frame-sum residual was 1.03e-09, and the effective zero/cap proportions were 4.29%/3.71% at the recorded solver tolerance. [Implementation](model.py)

## 3. Mathematical training loss

The geometry loss contains the bias budget, negative signed curvature and stable restoring soft-min. Negative curvature remains signed in the restoring term, and the bias budget alone uses the nonnegative part of the sampled minimum. Each configuration computes complete frames once. Cumulative geometry sums original feature contributions and uses the fixed prefix feature count as denominator. Prefix lengths 5, 10, 20 and 40 are equally weighted, with a 0.5 frame/cumulative split. Teacher loss averages complete frames without duplicate prefix supervision. [Unified loss](model.py)

## 4. Numerical verification and scale calibration

Finite differences passed the projected backward check away from active-set boundaries. Frame and prefix reductions matched the streamed arithmetic, and reconstructed oracle and uniform probes agreed with the original stored values. Every initialized architecture propagated finite nonzero gradients. At 16 train/validation controls, the compact float32 representation changed a float64 reference coefficient sum by at most 1.04e-07 in normalized units. Development scales were re-estimated on the 14 training scenes and A construction probes only. The fixed loss calibration used three training tracks and three initialized architectures, with `β=[4.0, 1.0, 1.0]`, `s_W=0.179817` and `s_G=0.0876472`. These constants calibrate initial gradient scale. Relative contributions can vary subsequently. [Numerical checks](numerical-verification.json) · [Raw calibration](loss-calibration.json) · [Train-only normalization](normalization.json) · [Frozen configuration](frozen.json)

## 5. Formal training

Nine AdamW configurations used the common seed, epoch budget and validation construction criterion. Each retained latest and best checkpoints, epoch-level training/validation logs, memory and throughput records. The execution ran locally on CPU, with two threads per job and at most four concurrent jobs. Total elapsed orchestration time was 13.7 minutes and paid resource cost was **$0**. The startup import collision in the initial controller was corrected before any model steps and the failed launch receipt was retained. [Training runs](runs) · [Queue receipt](queue-status.json) · [Selection before held-out scoring](results/SELECTION.json)

## 6. Validation and Test

All eleven conditions shared the same applicable observations, perturbations, weight-comparison populations and common archived physical candidates. Curvature statistics in this section average jointly held-out radii; radius-specific tables retain all seven radii, all partitions, the fitted spectra, axes and residuals. Checkpoint selection used only the construction probes of the four validation scenes. The best archived-candidate error refers to a finite bank. The original OCaMo tracker reproduced 5,280 archived state statuses and its largest residual-angle discrepancy was 2.22e-09°. Online descriptor shift for M2-G averaged 0.0043 in standardized input units with 0.23% visibility-status changes. Prediction plus descriptor computation averaged 6.83 ms/frame on the evaluation CPU. Reference states and distributions were never used to select or recalibrate models.

| Condition | Parameters | λ | Best epoch | Train objective | Validation G | Test MAE | Test Pearson | T1 wrong (%) | T40 wrong (%) | T40 min c | Online final (°) | Predict (ms) | Train (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | — | — | — | — | — | 0.234 | — | 40.55 | 36.48 | -1,256.3 | 3.578 | 0.00 | — |
| NumericalOracle | — | — | — | — | — | 0.000 | 1.000 | 2.77 | 0.05 | 1,534.6 | 3.018 | 0.00 | — |
| M0-W | 106 | 1.00 | 4 | 1.843 | 0.1770 | 0.187 | 0.394 | 40.01 | 36.81 | -1,613.3 | 3.556 | 6.31 | 2.2 |
| M0-G | 106 | 0.00 | 29 | -0.059 | -0.0034 | 0.801 | -0.045 | 40.49 | 37.33 | -44.5 | 3.749 | 6.39 | 6.7 |
| M0-H | 106 | 0.50 | 24 | 1.309 | 0.0328 | 0.306 | 0.228 | 40.10 | 36.65 | -475.8 | 3.623 | 6.34 | 6.5 |
| M1-W | 8,961 | 1.00 | 14 | 1.821 | 0.1640 | 0.181 | 0.404 | 39.81 | 36.31 | -1,553.9 | 3.510 | 6.43 | 5.5 |
| M1-G | 8,961 | 0.00 | 11 | -0.078 | -0.0063 | 0.961 | -0.011 | 40.15 | 36.55 | -56.4 | 3.615 | 6.58 | 4.5 |
| M1-H | 8,961 | 0.50 | 2 | 1.366 | 0.0237 | 0.348 | 0.160 | 40.52 | 37.07 | -455.4 | 3.558 | 6.49 | 2.0 |
| M2-W | 11,041 | 1.00 | 12 | 1.818 | 0.1658 | 0.179 | 0.404 | 39.83 | 36.37 | -1,562.0 | 3.519 | 6.69 | 4.7 |
| M2-G | 11,041 | 0.00 | 21 | -0.128 | -0.0115 | 0.854 | 0.010 | 40.09 | 35.32 | -57.2 | 3.517 | 6.83 | 6.7 |
| M2-H | 11,041 | 0.50 | 2 | 1.365 | 0.0200 | 0.363 | 0.143 | 40.61 | 36.97 | -428.1 | 3.581 | 6.76 | 2.3 |

[Comparison CSV](results/comparison.csv) · [Weight metrics by scene](results/weight-scene-summary.csv) · [Weight distributions](results/weights-by-frame.csv.gz) · [Descriptor strata](results/descriptor-weight-by-track.csv.gz) · [Geometry and clustered intervals](results/geometry-scene-summary.csv.gz) · [Paired geometry](results/geometry-paired-vs-original.csv.gz) · [Online trajectories](results/online-trajectories.csv) · [Paired online comparison](results/online-paired-vs-original.csv)

## 7. Results, acceptance and handoff

- **Weight imitation and capacity.** M2-W had the lowest diagnostic Test teacher MAE among learned models (0.179). M2-G obtained Test Pearson 0.010 and Spearman 0.028. Observable descriptors provide measurable predictive information to the extent reflected in those diagnostics. The best linear, pointwise and context configurations by frozen validation were M0-G, M1-G and M2-G, with G values -0.0034, -0.0063 and -0.0115. Relative to the best linear setting, the pointwise setting lowered validation G by 0.0029. Relative to that pointwise result, context lowered G by 0.0052. Linear capacity is therefore useful but insufficient to match the best tested geometry. One deterministic seed was used.
- **Supervision.** The best W, G and H configurations by frozen validation were M1-W, M2-G and M2-H, with G values 0.1640, -0.0115 and 0.0200. Direct geometry shifted validation G by -0.1755 relative to W. Hybrid shifted geometry by +0.0315 and Test teacher MAE by -0.4904 relative to G. This supports a geometry–imitation trade-off. Their Test metrics appear in the common table. The selected model's T5/T10/T20/T40 wrong-descent percentages were 37.93 / 36.99 / 35.69 / 35.32. Original gave 38.76 / 37.45 / 37.15 / 36.48% at those same lengths. At T40 and 0.05° the selected-minus-Original paired difference was -1.74 pp (scene-bootstrap 95% interval -4.11 to +0.72). These are held-out scene and probe results.
- **Constraint shape.** On jointly unseen T40 probes, negative curvature frequency was 10.01% for M2-G and 22.11% for Original. Mean positive curvature was 376.3 versus 1109.6 loss/rad². Fitted positive rank-three frequency was 59.72% versus 47.92%. Interpret the three measures jointly and within sampled radii.
- **Reference recovery.** The selected model's mean and median recovery were 0.526° and 0.542°. Its paired final-error change from Original was -0.061° (scene-bootstrap 95% interval -0.252 to +0.128°). Improved and worsened trajectory proportions were 72.2% and 27.8%. GT was used for outcome measurement only. Each frame's learned weight vector was fixed across the original finite-difference calls.

[Validation geometry](results/geometry-validation.png) · [Test geometry](results/geometry-test.png) · [Prefix geometry](results/geometry-prefix-test.png) · [Reference recovery curves](results/reference-online-test.png) · [Acceptance](ACCEPTANCE.json) · [Handoff](HANDOFF.md)

All new results are local and unpublished. [Official OCaMo implementation](https://github.com/moravecj/OCaMo/blob/1ac55de3c0eabb02f155cd44f7481117536c9526/python/inference/ocamo_drift_tracking.py) · [Published CARLA reproduction](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/85f489a840a65bacbbe139b9781fc062faac58e0/docs/ocamo/RESULTS.md)
