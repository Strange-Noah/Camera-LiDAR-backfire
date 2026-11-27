# OCaMo–BEVFusion final spatial recovery experiment

Originally finalized locally. Frozen Preselection-Off OCaMo, same-observation post-update detection: observe frame t → update six independent camera trackers → detect frame t. Six tracker states reset at each scene boundary. Translation unchanged.

## Population and acceptance

25 original sigma/seed conditions × 6,019 frames = 150,475 corrected predictions; 150 validation scenes per condition; 22,500 scene-camera trajectories. All trajectories, including worsening and zero-update cases, are retained. Five seeds are the variability population; frame/camera observations are not independent experiment replicates.

## Detection recovery

Positive paired recovery: 25/25 mAP conditions and 25/25 NDS conditions. All-condition mean changes: +0.1845 mAP percentage points; +0.1112 NDS percentage points.
Clean: mAP 68.5474%, NDS 71.3865%. LiDAR-only: mAP 64.6647%, NDS 69.2510%.

| σ | Perturbed mAP | Corrected mAP | ΔmAP ± SD (pp) | Recovery ηmAP | Perturbed NDS | Corrected NDS | ΔNDS ± SD (pp) | Recovery ηNDS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1° | 67.7061 | 67.8703 | +0.1643 ± 0.0482 | 0.2508 (n=5) | 70.8493 | 70.9610 | +0.1116 ± 0.0164 | 0.2597 (n=5) |
| 2° | 66.3223 | 66.5544 | +0.2321 ± 0.1177 | 0.1429 (n=5) | 70.0870 | 70.2269 | +0.1399 ± 0.0549 | 0.1405 (n=5) |
| 3° | 65.2788 | 65.4876 | +0.2088 ± 0.0588 | 0.0725 (n=5) | 69.5287 | 69.6622 | +0.1335 ± 0.0388 | 0.0819 (n=5) |
| 4° | 64.4845 | 64.6596 | +0.1752 ± 0.0687 | 0.0424 (n=5) | 69.0803 | 69.1820 | +0.1017 ± 0.0458 | 0.0435 (n=5) |
| 5° | 63.8332 | 63.9756 | +0.1424 ± 0.0470 | 0.0312 (n=5) | 68.7513 | 68.8208 | +0.0694 ± 0.0463 | 0.0271 (n=5) |

Both detection metrics improve on average over this fixed grid. This is a measured paired result for the frozen protocol, subject to the historical inference-path limitation; it is not evidence of universal recovery.

Values are percentages; variability is sample SD over the original five paired seeds, not a confidence interval. η is averaged from per-seed ratios, and omitted by the frozen pipeline where clean-minus-perturbed loss ≤0.0001. Raw differences remain in paired-detection.csv.

Corrected fusion versus LiDAR-only:
- σ=1°: mean mAP margin +3.2057 pp (5/5 above); mean NDS margin +1.7100 pp (5/5 above).
- σ=2°: mean mAP margin +1.8897 pp (5/5 above); mean NDS margin +0.9759 pp (5/5 above).
- σ=3°: mean mAP margin +0.8229 pp (4/5 above); mean NDS margin +0.4112 pp (4/5 above).
- σ=4°: mean mAP margin -0.0050 pp (2/5 above); mean NDS margin -0.0690 pp (2/5 above).
- σ=5°: mean mAP margin -0.6891 pp (1/5 above); mean NDS margin -0.4302 pp (1/5 above).

## Calibration and detection association

Initial mean error 4.577375°; final mean/median 4.164619° / 3.421676°. Improved 17238/22,500; worsened 5262/22,500; zero updates 0/22,500.

Associations use the mean calibration reduction over all36,114 actual per-frame camera states within each sigma/seed condition, paired with its dataset-level detection change (25 paired points). Per-condition time-averaged means/medians and separate scene-camera endpoint reductions are retained in calibration-detection-paired.csv. No final-scene calibration estimate is substituted for the per-frame states used in inference. The all-sigma association can be confounded by noise magnitude; within-sigma rows contain only five points and are descriptive. No causal or significance claim is based on these correlations. See calibration-detection-paired.csv and calibration-detection-association.csv.

| Population | Conditions | Pearson reduction vs ΔmAP | Pearson reduction vs ΔNDS |
|---|---:|---:|---:|
| all | 25 | 0.14241907253592687 | 0.36803514025229833 |
| 1 | 5 | -0.6798542178754687 | -0.39829728403339726 |
| 2 | 5 | 0.3907456461922253 | 0.6406055775042179 |
| 3 | 5 | 0.09334027646439907 | 0.5174110625193574 |
| 4 | 5 | -0.11351686169591982 | 0.06484769767570296 |
| 5 | 5 | 0.7361020481075052 | 0.5973425480871207 |

## Online timing

Early means the first 10 chronological observations of each scene; late means all remaining observations. Metrics use the same tokens/filtered GT for corrected and historical perturbed predictions within each period. Early and late contain different sample populations, so their difference is descriptive and does not isolate time as a cause.

| σ | Period | Samples | Filtered GT | ΔmAP ± SD (pp) | ΔNDS ± SD (pp) |
|---:|---|---:|---:|---:|---:|
| 1 | early | 1500 | 30309 | +0.0017 ± 0.0244 | -0.0046 ± 0.0075 |
| 1 | late | 4519 | 91552 | +0.2092 ± 0.0691 | +0.1389 ± 0.0241 |
| 2 | early | 1500 | 30309 | -0.0173 ± 0.0136 | -0.0037 ± 0.0109 |
| 2 | late | 4519 | 91552 | +0.3000 ± 0.1540 | +0.1800 ± 0.0701 |
| 3 | early | 1500 | 30309 | +0.0023 ± 0.0097 | +0.0003 ± 0.0093 |
| 3 | late | 4519 | 91552 | +0.2829 ± 0.0822 | +0.1730 ± 0.0517 |
| 4 | early | 1500 | 30309 | +0.0049 ± 0.0292 | -0.0003 ± 0.0097 |
| 4 | late | 4519 | 91552 | +0.2311 ± 0.0839 | +0.1338 ± 0.0573 |
| 5 | early | 1500 | 30309 | -0.0065 ± 0.0173 | -0.0120 ± 0.0193 |
| 5 | late | 4519 | 91552 | +0.2014 ± 0.0654 | +0.0984 ± 0.0621 |

Calibration residual-versus-frame curves, elapsed acquisition time and visibility summaries are in calibration-curves.csv and Figure 2. Exact endpoint distributions are in calibration-endpoints.csv. The milestone table preserves the adapter observation indices. Its population may decrease at late indices because scenes have different lengths; a late-index mean is not a fixed-cohort causal estimate.

| σ | Stored observation index | Camera observations | Mean elapsed (s) | Mean residual (°) |
|---:|---:|---:|---:|---:|
| 1 | 1 | 4500 | 0.000 | 1.525792 |
| 1 | 10 | 4500 | 4.489 | 1.525792 |
| 1 | 20 | 4500 | 9.486 | 1.300439 |
| 1 | 40 | 3960 | 19.439 | 1.164876 |
| 2 | 1 | 4500 | 0.000 | 3.051583 |
| 2 | 10 | 4500 | 4.489 | 3.051583 |
| 2 | 20 | 4500 | 9.486 | 2.842493 |
| 2 | 40 | 3960 | 19.439 | 2.630660 |
| 3 | 1 | 4500 | 0.000 | 4.577375 |
| 3 | 10 | 4500 | 4.489 | 4.577375 |
| 3 | 20 | 4500 | 9.486 | 4.398908 |
| 3 | 40 | 3960 | 19.439 | 4.165943 |
| 4 | 1 | 4500 | 0.000 | 6.103167 |
| 4 | 10 | 4500 | 4.489 | 6.103167 |
| 4 | 20 | 4500 | 9.486 | 5.936355 |
| 4 | 40 | 3960 | 19.439 | 5.700532 |
| 5 | 1 | 4500 | 0.000 | 7.628958 |
| 5 | 10 | 4500 | 4.489 | 7.628958 |
| 5 | 20 | 4500 | 9.486 | 7.467663 |
| 5 | 40 | 3960 | 19.439 | 7.222316 |

## Camera views and object classes

| Camera | Mean initial error (°) | Mean final error (°) | Improved | Worsened | Mean valid updates | Zero updates | Mean visible LiDAR fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| CAM_BACK | 3.927196 | 3.093262 | 87.73% | 12.27% | 30.127 | 0 | 0.13073 |
| CAM_BACK_LEFT | 4.043497 | 3.748137 | 74.96% | 25.04% | 30.127 | 0 | 0.10183 |
| CAM_BACK_RIGHT | 4.909992 | 4.811146 | 58.43% | 41.57% | 30.127 | 0 | 0.10410 |
| CAM_FRONT | 5.003922 | 4.642499 | 76.24% | 23.76% | 30.127 | 0 | 0.08101 |
| CAM_FRONT_LEFT | 5.032899 | 4.602654 | 78.88% | 21.12% | 30.127 | 0 | 0.09591 |
| CAM_FRONT_RIGHT | 4.546744 | 4.090018 | 83.44% | 16.56% | 30.127 | 0 | 0.09702 |

Camera comparisons include independent initial perturbations as well as view geometry. Mean residual differences alone do not isolate the effect of camera orientation or projection coverage.

| σ | Class with largest mean ΔAP | ΔAP ± seed SD (pp) | Class with smallest mean ΔAP | ΔAP ± seed SD (pp) |
|---:|---|---:|---|---:|
| 1 | motorcycle | +0.5366 ± 0.4299 | trailer | -0.1397 ± 0.1512 |
| 2 | motorcycle | +0.6997 ± 0.4083 | trailer | +0.0600 ± 0.2009 |
| 3 | motorcycle | +0.6377 ± 0.2788 | trailer | -0.0153 ± 0.0961 |
| 4 | motorcycle | +0.4492 ± 0.3040 | trailer | +0.0531 ± 0.0959 |
| 5 | motorcycle | +0.4099 ± 0.1440 | construction_vehicle | +0.0324 ± 0.2050 |

per-class-paired.csv contains all 250 matched class/condition AP comparisons; per-class-five-seed.csv contains class-wise means and seed SD at each noise level. These use accepted original class AP and the standard corrected official metric summaries. Class differences describe measured heterogeneity. The camera coverage column is the population-weighted mean of the stored visible-LiDAR-corners / total-LiDAR-corners fraction, over all150,475 observations per camera. It can be compared descriptively with residuals and updates; visibility and projection coverage do not establish a mechanism.

Object distance: the frozen completed evaluator does not provide paired distance-stratified AP. No additional distance scoring variant was introduced. Far-object recovery therefore remains unverified; no far-object benefit is claimed.

## Methodological limits and use

CPU reference admission: the unchanged legacy validator rejected sigma5_seed3 because one regenerated CAM_FRONT_RIGHT Q[0][0] differed from the saved value by1.1102230246251565e-16. The existing reviewed Spatial byte-pinned registry entrypoint was reused. Exact original manifest SHA, payload hashes, token ordering and effective-geometry checks remain required; no saved Q or prediction was changed. This admission repair is separate from the retained strict zero-prediction-identity FAIL.

Corrected predictions use the current B64 inference path, while Perturbed/Clean/LiDAR references reuse historical predictions. Strict zero prediction identity remains FAIL. Geometry/sample alignment passed the separate quantitative acceptance; typical center/dimension/confidence variation was comparable to historical A64/B64 variation, with larger yaw tails. Small detection changes cannot be exclusively attributed to calibration. This report does not relabel identity as PASS and does not repeat that investigation.

Use the complete paired grid and camera trajectories to select the frozen robustness baseline. Do not treat classifier accuracy, camera calibration recovery, and dataset detection recovery as interchangeable. No new OCaMo architecture, optimizer, preselection variant, training or inference was run during CPU finalization.

## Artifacts and reproduction

Figures 1–5 and primary CSV tables: ../recovered/outputs/figures/. Supplementary paired class, association and temporal aggregation tables accompany this report. Frozen scientific source revision e803cef; latest pre-finalization documentation checkpoint cb9b385. CPU-only controller adaptation is recorded in launch-submitted.json source hashes; no scientific infer/evaluate/analyze changes.
Durable predictions: volume p6vb29fmlu, /workspace/results/ocamo/2026-11-17-online-spatial-formal/outputs/predictions/. Calibration trajectories: same base /calibration/. Metadata, commands and scoring receipts remain under outputs/. CPU continuation config/log are under cpu-final-2026-11-18/.
Reproduction: restore original packed outputs with ocamo.online_spatial.packed_persistence; run ocamo.online_spatial.ops.production --config <durable-base>/cpu-final-2026-11-18/config.json with evaluation_only=true and prioritize_inference_only=false under an explicitly authorized bounded environment. Completed receipts skip scoring; no GPU execution is requested. The source/runtime/paths and guard deadline must be revalidated for any future execution; do not reuse expired authorization.
Published historical baseline: https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/85f489a840a65bacbbe139b9781fc062faac58e0/docs/ocamo/FULL_METHOD_RESULTS.md . New results remain unpublished; GitHub read-only.


## Final acceptance and resources — 2026-11-18

COMPLETE: 25/25 conditions, 150,475 predictions, 25 full scores and all paired early/late scores. The 309-file core archive was retrieved and independently rechecked against every recorded SHA256. All five figures were visually inspected: readable axes/legends and no clipping observed. Supplementary class/condition, temporal and camera tables are complete. No planned CPU scoring remains unfinished. Distance-stratified AP is unavailable in the frozen evaluator and remains UNVERIFIED.

Temporary GPU v3cu1prdq41crh was deleted at 05:29:39 CST. Final temporary CPU oieasgdocp1vff was deleted at 19:33:19 CST. Final independent control-plane reads confirmed both absent (GET404 and account-list absence) and original 150GB network volume p6vb29fmlu preserved. Current account balance at confirmation: $7.7085; account rate $0.015/hour for retained storage.

Cumulative CPU-finalization spend upper estimate including temporary container disks: $0.780756, below authorized $0.79 (existing storage excluded). This includes unsuccessful allocations/idle attempts and is not a posted invoice. Previously recorded GPU allocation-time upper bound: 22.7918 hours, compute upper estimate $15.7637, with container charges separately recorded in the GPU execution evidence, within its $27 grant. Resource receipts, retrieval hashes and final statuses: ../final-acceptance.json and ../final-resource-confirmation.json. All raw predictions/calibration trajectories remain on the original volume. New reports/source changes are local and unpublished; GitHub remains read-only.
