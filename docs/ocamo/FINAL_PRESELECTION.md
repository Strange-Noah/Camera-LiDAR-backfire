# Final Preselection training and On/Off ablation — 2026-11-16

Status: **EXECUTED using the authorized maximum-eligible-data fallback. Preselection investigation closed.**

The existing physically available data cannot supply 10,000 eligible training observations. The final frozen checkpoint remains the accepted **3,609 unique frames / 90 independent training scenes**, short by **6,391**. No larger model was trained and no training-scale improvement is claimed. The unchanged model was frozen before the paired benchmark. Keep **Preselection Off** as the primary unweighted calibration baseline: On gives a small final-group benefit but worsens development and aggregate recovery.

## Frozen training population and checkpoint

The execution discovered all three existing metadata-bearing nuScenes roots under `/workspace/datasets`: `nuscenes`, `nuscenes-trainval-smoke`, and `nuscenes-validation`. It reused the existing same-sample CAM_FRONT/LIDAR_TOP keyframe eligibility, physical-file checks, 60 ms alignment bound and token deduplication. After excluding the complete frozen validation/test scenes and all six online scenes, the capacity is exactly 3,609 frames in the original 90 training scenes. There were no additional eligible training scenes or frames. This is the capacity of the current mounted roots under the accepted pipeline, not a claim that full nuScenes data are missing everywhere.

The 30 validation and 30 classifier-test scenes (480 observations each) remain unchanged. Their unused frames were not reassigned to training. The six online scenes remain scene-disjoint from all classifier partitions. The training manifest contains 3,609 distinct camera and 3,609 distinct LiDAR sensor identities. Labels: 1,148 suitable and 2,461 unsuitable.

Reuse preserves the exact 100-round, 42-feature binary LogitBoost regression-stump model and its validation-calibrated 40% rejection threshold. Training is deterministic and consumes no random seed; the frozen configuration explicitly records `random_seed: null` with that explanation. Online perturbation seeds remain `[0, 1]`. Feature extraction, automatic labels, Gaussian correlation, dynamic support and optimizer are unchanged.

Final and previous model SHA-256: `b3b056dbf24c012d1aa0c22458f45a4379c0f003c81805bb86527ed59bd99301`.

Frozen deliverables: [model](final_preselection/final-model.json), [training manifest](final_preselection/training-manifest.csv), [configuration](final_preselection/training-config.json), [evaluation manifest](final_preselection/evaluation-manifest.json), [pre-online freeze record](final_preselection/frozen.json), [source hashes](final_preselection/source-sha256.txt). The configuration hashes the original full labeled-feature cache retained remotely; no sensor data were downloaded.

## Classification, separate from calibration recovery

The previous 3,609-frame model and final reused model were scored on the **same frozen observations, labels, feature columns and respective unchanged threshold**. Every reported value is identical; change is **0 percentage points**. The main comparison uses clean 42-D features, matching the previous checkpoint validation metric. Positive class means suitable for calibration.

| Model / fixed population | Accuracy | Balanced accuracy | Precision | Recall | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous 3,609 / validation (480) | 62.08% | 70.50% | 41.67% | 89.55% | 120 | 178 | 168 | 14 |
| Final frozen 3,609 / validation (480) | 62.08% | 70.50% | 41.67% | 89.55% | 120 | 178 | 168 | 14 |
| Previous 3,609 / test (480) | 52.29% | 59.67% | 44.09% | 91.30% | 168 | 83 | 213 | 16 |
| Final frozen 3,609 / test (480) | 52.29% | 59.67% | 44.09% | 91.30% | 168 | 83 | 213 | 16 |

Confusion matrices, rows actual `[unsuitable, suitable]`, columns predicted `[unsuitable, suitable]`: validation `[[178,168],[14,120]]`; classifier-test `[[83,213],[16,168]]`. Raw accuracy is below majority-class accuracy (72.08% validation, 61.67% test); high suitable recall does not imply strong precision.

The cached runtime-corrupted classifier-test features also remain unchanged: balanced accuracy 58.86% (`runtime_plus`) / 59.30% (`runtime_minus`), accuracy 51.67% / 52.08%, precision 43.65% / 43.92%, recall 89.67% / 90.22%. These are classifier measurements, not online calibration recovery. Full confusion counts and all fixed feature-column metrics are in [classification.json](final_preselection/classification.json).

## Paired 40-observation recovery

Executed immediately after freezing: 12 paired trajectories across the existing three development and three final scenes, seeds 0/1, sigma 0.5 degrees per axis. Each arm receives the same 40 unique observed frames, timestamps and persistent camera-local error. Off passes all observations; On applies the frozen classifier. The objective, optimizer, dynamic support and ten-accepted-frame burn-in are identical. This does not change or rerun CARLA or the noise grid. Both online populations have historical exposure; no new untouched-test claim is made.

| Population / arm | Initial mean ° | Final mean ° | Final median ° | Improved | Accepted | Updates | Zero-update trajectories | Mean final/initial | Mean relative recovery |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| development / Off | 0.575351 | 0.476650 | 0.391174 | 4/6 | 240 | 180 | 0 | 0.942491 | 5.75% |
| development / On | 0.575351 | 0.548309 | 0.521756 | 2/6 | 168 | 108 | 2 | 1.065897 | -6.59% |
| final / Off | 0.809787 | 0.559031 | 0.576494 | 5/6 | 240 | 180 | 0 | 0.832421 | 16.76% |
| final / On | 0.809787 | 0.543035 | 0.557066 | 5/6 | 209 | 149 | 0 | 0.809183 | 19.08% |
| all / Off | 0.692569 | 0.517841 | 0.550284 | 9/12 | 480 | 360 | 0 | 0.887456 | 11.25% |
| all / On | 0.692569 | 0.545672 | 0.557066 | 7/12 | 377 | 257 | 2 | 0.937540 | 6.25% |

Final/initial is the existing recovery ratio (lower is better). Relative recovery is `1 − final/initial`, averaged per trajectory (higher is better); it is not the ratio of population means. Improved means final SO(3) error below that trajectory’s initial error. Updates count the existing tracker’s `UPDATED` events, after accepted-frame burn-in.

| Population | Scene prefix / seed | Initial ° | Off final ° | On final ° | Off/On accepted | Off/On updates |
|---|---|---:|---:|---:|---:|---:|
| development | 01452fbf / 0 | 0.361783 | 0.818421 | 0.787521 | 40/34 | 30/24 |
| development | 01452fbf / 1 | 0.700111 | 0.967113 | 0.823568 | 40/36 | 30/26 |
| development | 01e4fcbe / 0 | 0.673620 | 0.395113 | 0.381046 | 40/39 | 30/29 |
| development | 01e4fcbe / 1 | 0.800284 | 0.387236 | 0.381414 | 40/39 | 30/29 |
| development | 034dee16 / 0 | 0.254208 | 0.206283 | 0.254208 | 40/10 | 30/0 |
| development | 034dee16 / 1 | 0.662098 | 0.085737 | 0.662098 | 40/10 | 30/0 |
| final | 265f002f / 0 | 0.775881 | 0.368495 | 0.368495 | 40/40 | 30/30 |
| final | 265f002f / 1 | 1.551537 | 0.608799 | 0.608799 | 40/40 | 30/30 |
| final | 26a6b03c / 0 | 0.987283 | 0.695634 | 0.641058 | 40/36 | 30/26 |
| final | 26a6b03c / 1 | 0.379145 | 0.580689 | 0.567098 | 40/35 | 30/25 |
| final | 2abb3f35 / 0 | 0.590664 | 0.528268 | 0.525725 | 40/29 | 30/19 |
| final | 2abb3f35 / 1 | 0.574210 | 0.572300 | 0.547034 | 40/29 | 30/19 |

Full scene identities, per-trajectory ratios and counts: [paired CSV](final_preselection/paired-results.csv). All 40-frame histories: [paired results](final_preselection/paired-results.json).

![Paired final SO(3) errors](final_preselection/paired-comparison.png)

Final-group mean error decreases by 0.0160° (2.86% relative to Off mean), with 5/6 improvements in both arms. Development mean increases by 0.0717°, improvements fall from 4/6 to 2/6, and On has two zero-update trajectories. Across both populations On increases mean final error from 0.517841° to 0.545672°, with 7/12 improvements versus 9/12 Off. The model therefore does not provide a consistent 40-frame recovery advantage. These small, historically exposed populations do not establish statistical superiority. A more extensively trained model was not available, so its potential effect remains untested.

## Execution, verification and closure

Execution source: local base `bf1d3c2a42c8048db9ff0428b32f9f5e03fcbd7f` plus the focused final orchestration driver; exact executed Python hashes are frozen. All 24 trajectory results reproduce the prior same-model benchmark within 0 absolute error, with identical accepted/update counts. Essential manifest uniqueness, scene isolation, model/config hashes and paired inputs passed [verification](final_preselection/verification.json). The comparison figure was visually checked.

The user authorized only original CPU `h369s5s77xhlqi`, 90 minutes/$0.09. The original environment and volume were reused, with no downloads, dependency installs, resource creation, GPU work or unrelated experiments. The CPU was stopped and independently GET-confirmed **EXITED** after completion; volume `p6vb29fmlu` remains mounted/preserved. See [cleanup](final_preselection/cleanup.json). Measured upper compute estimate is $0.00553 excluding existing storage, not a final invoice.

Remote raw results: `/workspace/results/ocamo/2026-11-16-final-preselection/executed`. Original feature/label cache: `/workspace/results/ocamo/2026-11-16-unified-short/checkpoints/expanded-labels.json`. All prior accepted results remain intact. These new artifacts and this report are **local and unpublished**; GitHub was not modified. Already-published historical reports: [official baseline](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/85f489a840a65bacbbe139b9781fc062faac58e0/docs/ocamo/RESULTS.md), [full-method reconstruction](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/85f489a840a65bacbbe139b9781fc062faac58e0/docs/ocamo/FULL_METHOD_RESULTS.md).

Both requested stages are closed using the explicitly permitted data-shortfall fallback. Freeze Preselection Off for the main baseline; retain the final 3,609-frame model for reproducibility. Do not continue preselection training or add ablations. Calibration-based robustness work is a separate future task; none was started.
