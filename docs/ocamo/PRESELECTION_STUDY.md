# Frame Preselection training and validation

Status: methodology review, expanded training, independent classification test and paired online validation complete.

| Component | Source and conformance |
|---|---|
| 30 LiDAR counts | Reconstructed from paper III-G1 and Fig. 7a. Fifteen 5 m radial bins across 0–75 m, split by camera left/right, using projected corners in the image. Camera-local side convention, per-frame nuScenes intrinsics and ego poses are dataset adaptations. |
| 12 camera statistics | Reconstructed from III-G1 and Fig. 7b. Two statistics across six regions below the top quarter. Existing code uses edge counts and the mean ratio of larger to smaller horizontal/vertical neighbor counts over edge pixels. Exact integer boundaries and zero-denominator handling remain unverified. Fixed OpenCV grayscale Canny is a port choice. |
| Automatic label | Reconstructed from III-G2. Three one-axis Gaussian loss sweeps over ±0.05 rad at 0.005 rad steps, suitable when minima stay within 0.01 rad. Conservative tied-minimum treatment is a reconstruction choice. |
| LogitBoost | Paper V-D uses MATLAB LogitBoost and scene-separated cross-validation. Pinned public inference repository contains no named preselection/training source or trained classifier. The existing binary Newton update uses weighted least-squares stumps, 100 rounds, deterministic split tie handling and probability/weight floors. The update matches the binary algorithm structure in Friedman et al. Exact tree settings, model parameters and training corpus are unavailable. |
| Threshold and rejection | Reconstructed validation score quantiles for target rejection 0%, 20%, 40%, 60%. Report actual rejection when quantile ties occur. The 40% operating point is fixed for online comparison. |
| Tracker on rejection | Dataset adapter leaves the existing tracker state and burn-in counters untouched on rejected frames. Report all post-burn-in updates and held states. The earlier 20-update acceptance rule does not apply. |

[OCaMo paper, Sections III-G and V-D](https://dspace.cvut.cz/entities/publication/1f956869-3ec5-4b0e-9092-456592e5c324) · [Pinned official source](https://github.com/moravecj/OCaMo/tree/1ac55de3c0eabb02f155cd44f7481117536c9526) · [Friedman, Hastie and Tibshirani](https://doi.org/10.1214/aos/1016218223)

The archived inventory verifies 12 prior training, four validation and six frozen online evaluation scenes had paired keyframes at the time of the previous run. The expanded audit checks actual same-sample CAM_FRONT/LIDAR_TOP keyframe files in each listed remote root, requires a gap of at most 60 ms, deduplicates sample tokens, and retains scene descriptions when available. The expanded audit below supersedes the earlier 22-scene availability record. The locally retained metadata has no matching local sensor archive.

For the expanded run, exclude all six frozen Gate A scenes before building classifier splits. Sort scene tokens with at least eight eligible paired keyframes. Assign ranks modulo five to validation (0), test (1), or train (2–4). Take up to 16 evenly spaced keyframes per scene. Fit at the smaller of 12 or all training scenes, half the available training scenes, and all available training scenes, deduplicating sizes. The deterministic learner has no random seed. Runtime feature comparisons on held-out classifier scenes use both signs of the same SHA-256-derived seed-0 perturbation at 0.5° per axis. Ground-truth calibration is used for offline labels and clean comparison features. Online scoring uses corrupted nominal features with the existing seeds 0 and 1. The report measures classifier errors, acceptance-conditioned label rates and clean endpoint margins, and then records online residuals separately for each frozen scene and seed.

## Completed local cache check

The old cached feature vectors and labels contain 96 training frames (29 suitable) and 32 validation frames (15 suitable). At 40% requested rejection:

| Train scenes / frames | Validation accuracy | Balanced accuracy |
|---|---:|---:|
| 6 / 48 | 56.25% | 56.86% |
| 12 / 96 | 43.75% | 44.31% |

The validation majority reference is 53.125%. These are the same scenes used to calibrate the score threshold, with no independent classifier test and no paired runtime features in this cache. The results neither select the smaller model nor establish a learning trend. See [cached metrics](full_method/preselection-cached-validation.json). The local audit found no confirmed discrepancy in the published high-level feature counts or sweep settings that justifies a feature change before the expanded run.

## Remaining execution

Use the frozen remote inventory at `/workspace/results/ocamo/2026-11-09-full-method-gate-a/inventory-check/inventory.json`. It contains the original ordered evaluation pairs. Set the first root to its original validation data root so the online observations resolve exactly as before.

```sh
"$P" -B ocamo/full_method/expanded_preselection.py \
  --roots "$D" /workspace/datasets/nuscenes /workspace/datasets/nuscenes-trainval-smoke \
  --frozen-inventory "$FROZEN" --support-results "$OUT/support/support.json" \
  --output "$OUT/preselection"
```

If the paired online and objective results clearly favor fixed runtime support, pass `--online-support fixed_runtime` to apply it to both arms. Use `--audit-only` with a separate fresh output for the file audit. Existing CPU `h369s5s77xhlqi` was read as EXITED, 2 vCPU / 4 GB and $0.06/hour on 2026-11-13. Proposed initial run cap is 90 minutes and $0.09 compute, excluding existing storage. Throughput and total population are unknown until the audit. If necessary, save the audit and available results before stopping, then estimate the remaining work from observed throughput. No downloads are required by the plan.


## Executed volume audit

The streamed scan verified 150 eligible development scenes with 6,020 distinct
paired frames (39–41 per scene), excluding the six original online scenes.
There were 144 eligible scenes represented in the validation root and six in
the original nuScenes root after deduplication. The smoke root supplied no
additional eligible pairs. The deterministic split is 90 training, 30 threshold
validation, and 30 classifier test scenes. Sampling 16 frames per scene gives
1,440 / 480 / 480 observations. The planned nested training sizes for this
inventory are 12 / 45 / 90 scenes, or 192 / 720 / 1,440 frames.

All 150 scenes have descriptions. Case-insensitive substring counts are 17
mentioning night, 27 rain, 53 intersection, eight traffic, 11 pedestrian and
three residential. These tags overlap and describe only explicit mentions.
Unmentioned conditions were not inferred.

The first remote process was killed while loading the metadata arrays. The
container recorded one out-of-memory kill. A bounded streaming decoder allowed
the same audit and split policy to continue on the existing 4 GB CPU.

## Classifier learning curve and independent test

The 1,440 training frames contain 439 suitable and 1,001 unsuitable labels. The threshold validation split contains 134 suitable and 346 unsuitable labels. The independent test split contains 184 suitable and 296 unsuitable labels.

At the 40% validation rejection target:

| Train frames | Clean accuracy / balanced | Runtime + accuracy / balanced | Runtime − accuracy / balanced |
|---:|---:|---:|---:|
| 192 | 47.92% / 55.20% | 47.92% / 55.30% | 48.12% / 55.57% |
| 720 | 50.83% / 57.26% | 50.42% / 56.92% | 51.67% / 58.24% |
| 1440 | 55.00% / 61.66% | 55.00% / 61.66% | 55.42% / 62.00% |

Full-model test metrics at the four validation operating points:

| Target | Feature pose | Test rejection | Accuracy | Balanced | Precision | Recall | TP/TN/FP/FN |
|---:|---|---:|---:|---:|---:|---:|---|
| 0.00% | features | 0.00% | 38.33% | 50.00% | 38.33% | 100.00% | 184/0/296/0 |
| 0.00% | runtime_plus | 0.00% | 38.33% | 50.00% | 38.33% | 100.00% | 184/0/296/0 |
| 0.00% | runtime_minus | 0.00% | 38.33% | 50.00% | 38.33% | 100.00% | 184/0/296/0 |
| 20.00% | features | 10.62% | 46.04% | 55.53% | 41.26% | 96.20% | 177/44/252/7 |
| 20.00% | runtime_plus | 10.62% | 46.04% | 55.53% | 41.26% | 96.20% | 177/44/252/7 |
| 20.00% | runtime_minus | 10.62% | 46.04% | 55.53% | 41.26% | 96.20% | 177/44/252/7 |
| 40.00% | features | 24.17% | 55.00% | 61.66% | 45.60% | 90.22% | 166/98/198/18 |
| 40.00% | runtime_plus | 24.17% | 55.00% | 61.66% | 45.60% | 90.22% | 166/98/198/18 |
| 40.00% | runtime_minus | 24.58% | 55.42% | 62.00% | 45.86% | 90.22% | 166/100/196/18 |
| 60.00% | features | 49.58% | 58.33% | 58.92% | 46.69% | 61.41% | 113/167/129/71 |
| 60.00% | runtime_plus | 49.79% | 58.13% | 58.64% | 46.47% | 60.87% | 112/167/129/72 |
| 60.00% | runtime_minus | 48.96% | 58.13% | 58.85% | 46.53% | 61.96% | 114/165/131/70 |


The always-unsuitable test reference has 61.67% accuracy and 50% balanced
accuracy. At the fixed 40% target, the largest model reaches 61.66–62.00%
balanced accuracy with 55.00–55.42% accuracy. The target removes 40% of
validation frames and 24.17–24.58% of test frames, with scene-level rejection
spanning 0–100% and accuracy 12.5–100% for the two runtime variants.
Clean and runtime feature construction yield similar aggregate results for
these paired perturbations at sigma 0.5° per axis. Larger noise is untested.

For runtime (+), accepted / rejected frames are suitable by the sweep label
45.60% / 15.52% of the time. The correct endpoint has lower Gaussian loss
than zero correction on 79.95% / 70.69% of these frames. For runtime (−),
the corresponding label rates are 45.86% / 15.25%, and endpoint preferences
are 77.07% / 70.34%. These are frame-level associations on the held-out
classifier split, not measured optimizer outcomes. The original Gaussian
sum can also reflect support counts. The support ablation describes that
sensitivity on the paired diagnostic subset.

[Learning curve](followup/learning-curve.png) · [Classifier metrics by scene
and threshold and trained model](followup/classifier.json) · [Exact dataset
split and availability](followup/audit.json).

## Paired online validation

Both arms used dynamic runtime support, identical frozen camera/LiDAR pairs
and the original seed 0/1 perturbations. Six scenes and two seeds produce
12 paired trajectories. The reconstructed estimator and burn-in are shared.

| Arm | Mean initial → final SO(3) error | Improved / degraded / zero updates | Accepted / rejected | Effective updates total (range) |
|---|---|---|---|---|
| Full, no preselection | 0.692569° → 0.516814° | 9 / 3 / 0 | 482 / 0 | 362 (30–31) |
| Full, new preselection | 0.692569° → 0.577623° | 5 / 5 / 2 | 313 / 169 | 198 (0–29) |

Both arms had zero severe final divergences under the previously reported
criterion of final error exceeding both 2° and twice the initial error.
The new preselector rejects 35.06% of online records. Two trajectories never
finish burn-in. The classifier can identify frames that better fit the offline
suitability tests, but online calibration gets worse on this frozen comparison.
Retain OCaMo without preselection as the main nuScenes calibration baseline.

[Paired online results](followup/online-summary.csv) · [Trajectory
figure](followup/online-trajectories.png) · [Online configuration](followup/online-config.json).

The remote run used the existing CPU environment and dataset. The raw labels
and trajectories remain under
`/workspace/results/ocamo/2026-11-13-support-preselection/preselection-streamed`.
The execution base is `85f489a840a65bacbbe139b9781fc062faac58e0`, with local
follow-up files identified by the [verified remote source hashes](followup/executed-source-sha256.txt).
Runpod read-back confirmed EXITED with the volume retained. The elapsed upper
bound was 940.23 seconds, corresponding to approximately $0.01567 compute at
$0.06/hour, excluding existing storage. [Cleanup record](followup/cleanup.json).
