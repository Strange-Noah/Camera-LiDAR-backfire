# 200-scene acquisition, final Preselection and 40-frame ablation

**Status: acquisition, one final 10,000-frame training, and matched online evaluation EXECUTED. New results are local and unpublished.**

Continued from local `9379e947ad9400e7ab9657566ea15479d73ff92f`. The user explicitly reopened only this dataset extension and final comparison. The prior3,609-frame checkpoint, reports and experimental outputs remain unchanged. No CARLA, Support Selection, noise-grid, GPU or Conditional Weighting work was run.

## Acquisition and storage

Allocated200 previously unused official-training scenes before training:160 train,20 validation,20 test. Their actual scene names were checked against the official devkit training list. They have zero overlap with the union of all recorded previous classifier/development/online scenes. Allocation seed0 uses the frozen SHA256 ordering; no scene selection or partition was tuned using labels or recovery outcomes.

[Scene IDs, names and roles](scene_expansion_200/acquisition/selected-scenes.csv) · [preallocated scene tokens and metadata hashes](scene_expansion_200/allocation.json) · [requested sensor identities/calibration/pose references](scene_expansion_200/requested-files.csv).

| New partition | Scenes | Acquired genuine keyframes | Used for labeling |
|---|---:|---:|---:|
| Training |160|6,427|6,391|
| Validation |20|798|798|
| Test |20|802|802|

All8,027 requested keyframe pairs were acquired (16,054 files). Only CAM_FRONT keyframe images and LIDAR_TOP keyframe point clouds were retained. No files were already present for reuse; no duplicates were made. Full calibration/ego-pose metadata are reused through a link to the existing full metadata directory. The36 remaining acquired training frames are explicitly excluded from fitting to stop at10,000 observations.

| Storage / transfer measurement | Bytes |
|---|---:|
| Existing volume quota, conservative decimal interpretation |150,000,000,000|
| Measured initial volume usage |135,861,343,744|
| Initial free quota under that interpretation |14,138,656,256|
| HEAD-measured compressed full-archive upper bound |44,902,690,772|
| Actual compressed stream bytes read |44,873,015,295|
| Preliminary retained-data estimate |6,756,674,442|
| Actual retained sensor payload |6,731,423,701|
| Actual allocated dataset disk usage |6,747,351,552|
| Final allocated run/output usage |43,998,720|
| Final measured total volume usage |142,652,698,112|
| Final measured free quota |7,347,301,888|
| Compressed archives retained |0|
| Maximum reserved new payload including active members |6,731,423,701|
| Temporary member-file upper bound (two simultaneous members) |1,395,200|

Two streamed official keyframe-only archives were processed at a time; unused modalities were skipped without retention. Atomic temporary members were renamed into place without a duplicate final copy. The temporary bound above is conservative, derived from the largest retained member and two workers, not a separately sampled instantaneous maximum. Temporary member bytes are already included in the reserved payload counter. No complete tgz was stored and no whole-archive checksum claim is made; each retained member has an exact size and SHA256 record.

Per-file capacity enforcement kept5GiB of safety reserve,1GiB of output allowance and64MiB buffer allowance within the existing150GB quota. The preliminary2GiB output allowance was reduced to1GiB before acquisition, sufficient for the small manifests/models/label caches; actual run files are separately measured. No storage purchase, expansion, new volume, existing-file deletion or Mac sensor download occurred.

[Actual acquisition/stream counters](scene_expansion_200/acquisition/complete.json) · [file sizes and hashes](scene_expansion_200/acquisition/acquired-files.jsonl) · [post-acquisition quota measurement](scene_expansion_200/acquisition/usage-after-acquisition.json) · [final measured usage](scene_expansion_200/acquisition/usage-final.json).

Remote dataset: `/workspace/datasets/nuscenes-ocamo-200`. Remote run and full feature/label caches: `/workspace/results/ocamo/2026-11-16-scene-expansion-200`. Source archive base: `https://d36yt3mvayqw5m.cloudfront.net/public/v1.0/`, keyframe archives01–10. Runpod documents no data-transfer fees; paid execution used only the specifically authorized original CPU.

## Frozen final checkpoint and populations

One new100-round binary LogitBoost regression-stump model uses the unchanged42-D feature extraction, automatic labels and training procedure. It retains all3,609 original training rows and adds6,391 unique observations from all160 new training scenes: **10,000 frames,250 independent scenes**. Fixed time-order round-robin frame selection keeps every new training scene represented. The learner/labels have no stochastic operation, recorded as training seed `null`; allocation seed0 and benchmark seeds0/1 are explicit.

The original480 validation and480 test observations remain frozen. Enlarged validation contains1,278 observations/50 scenes; enlarged classifier test1,282/50 scenes. Original train/validation/test and both online populations remain scene-disjoint. This is a project classifier split; no official nuScenes detection score is claimed.

New model SHA256: `26bbdc9b6b12d6abd20364aac5afc8f7faf716983e5994aa356848019a722c25`. Original unchanged model SHA256: `b3b056dbf24c012d1aa0c22458f45a4379c0f003c81805bb86527ed59bd99301`.

Old threshold remains `-0.9470189507224769`. New threshold `-0.5729059213735047` follows the same40% validation-score quantile rule using enlarged validation. No test or online threshold tuning occurred. Thus the new checkpoint includes both training-data extension and the prescribed enlarged-validation calibration; the comparison does not isolate training size from threshold calibration.

[Frozen model](scene_expansion_200/executed/final-model.json) · [10,000-frame manifest](scene_expansion_200/executed/training-manifest.csv) · [configuration, scene lists and seeds](scene_expansion_200/executed/training-config.json) · [evaluation manifests](scene_expansion_200/executed/evaluation-manifest.json) · [pre-online freeze record](scene_expansion_200/executed/frozen.json) · [executed source hashes](scene_expansion_200/executed/executed-source-sha256.txt).

## Classification on matched populations

Both models use exactly the same observations and automatic labels within each row population. The following main comparison uses the original clean feature column; positive means suitable. Matrices use actual rows `[unsuitable,suitable]`, predicted columns `[unsuitable,suitable]`: `[[TN,FP],[FN,TP]]`.

| Population | Model | Accuracy | Balanced accuracy | Precision | Recall | Confusion matrix |
|---|---|---:|---:|---:|---:|---|
| original_validation (480) | old_3609 | 62.08% | 70.50% | 41.67% | 89.55% | [[178,168],[14,120]] |
| original_validation (480) | new_10000 | 67.08% | 69.39% | 44.64% | 74.63% | [[222,124],[34,100]] |
| enlarged_validation (1278) | old_3609 | 53.76% | 64.13% | 39.39% | 91.41% | [[325,557],[34,362]] |
| enlarged_validation (1278) | new_10000 | 59.39% | 65.43% | 41.98% | 81.31% | [[437,445],[74,322]] |
| original_test (480) | old_3609 | 52.29% | 59.67% | 44.09% | 91.30% | [[83,213],[16,168]] |
| original_test (480) | new_10000 | 56.88% | 62.98% | 46.72% | 89.13% | [[109,187],[20,164]] |
| enlarged_test (1282) | old_3609 | 50.70% | 59.70% | 41.31% | 91.03% | [[234,591],[41,416]] |
| enlarged_test (1282) | new_10000 | 56.08% | 61.34% | 43.65% | 79.65% | [[355,470],[93,364]] |

Runtime-corrupted feature test results (same cached seed0 error signs, separate from online recovery):

| Test population / feature column | Model | Accuracy | Balanced accuracy | Precision | Recall | Confusion matrix |
|---|---|---:|---:|---:|---:|---|
| original_test / runtime_plus | old_3609 | 51.67% | 58.86% | 43.65% | 89.67% | [[83,213],[19,165]] |
| original_test / runtime_plus | new_10000 | 56.88% | 62.98% | 46.72% | 89.13% | [[109,187],[20,164]] |
| original_test / runtime_minus | old_3609 | 52.08% | 59.30% | 43.92% | 90.22% | [[84,212],[18,166]] |
| original_test / runtime_minus | new_10000 | 57.08% | 63.15% | 46.86% | 89.13% | [[110,186],[20,164]] |
| enlarged_test / runtime_plus | old_3609 | 50.31% | 59.30% | 41.07% | 90.59% | [[231,594],[43,414]] |
| enlarged_test / runtime_plus | new_10000 | 55.69% | 60.99% | 43.37% | 79.43% | [[351,474],[94,363]] |
| enlarged_test / runtime_minus | old_3609 | 50.16% | 59.13% | 40.97% | 90.37% | [[230,595],[44,413]] |
| enlarged_test / runtime_minus | new_10000 | 55.38% | 60.70% | 43.15% | 79.21% | [[348,477],[95,362]] |

All feature-column results and majority-class references are preserved in [classification.json](scene_expansion_200/executed/classification.json). Classification accuracy and online calibration recovery are different measurements.

## Same40-frame online evaluation

Three arms share exactly the same frozen six scenes, first40 observed frames/timestamps, camera-local persistent errors, sigma0.5° per axis, seeds0/1, dynamic support, Gaussian objective and three-axis tracker. Only the preselector differs: Off, frozen3,609 model, new10,000 model. Each model was frozen before online evaluation. Ten accepted frames are the existing burn-in; rejected frames do not become updates. Both online groups have historical exposure; no new untouched-test claim is made.

| Population / arm | Mean initial ° | Mean final ° | Median final ° | Improved | Accepted | Valid updates | Zero-update trajectories | Mean final/initial | Mean relative recovery |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| development / off | 0.575351 | 0.476650 | 0.391174 | 4/6 | 240 | 180 | 0 | 0.942491 | 5.75% |
| development / old_3609 | 0.575351 | 0.548309 | 0.521756 | 2/6 | 168 | 108 | 2 | 1.065897 | -6.59% |
| development / new_10000 | 0.575351 | 0.555606 | 0.521756 | 2/6 | 128 | 88 | 2 | 1.094157 | -9.42% |
| final / off | 0.809787 | 0.559031 | 0.576494 | 5/6 | 240 | 180 | 0 | 0.832421 | 16.76% |
| final / old_3609 | 0.809787 | 0.543035 | 0.557066 | 5/6 | 209 | 149 | 0 | 0.809183 | 19.08% |
| final / new_10000 | 0.809787 | 0.603092 | 0.583873 | 4/6 | 140 | 80 | 0 | 0.864385 | 13.56% |
| all / off | 0.692569 | 0.517841 | 0.550284 | 9/12 | 480 | 360 | 0 | 0.887456 | 11.25% |
| all / old_3609 | 0.692569 | 0.545672 | 0.557066 | 7/12 | 377 | 257 | 2 | 0.937540 | 6.25% |
| all / new_10000 | 0.692569 | 0.579349 | 0.583873 | 6/12 | 268 | 168 | 2 | 0.979271 | 2.07% |

Final/initial is the existing ratio (lower is better); relative recovery is the trajectory mean of `1 − final/initial` (higher is better). Improved means final error below initial error; valid updates use the unchanged tracker `UPDATED` status.

[Compact paired table](scene_expansion_200/executed/paired-results.csv) · [complete40-frame histories](scene_expansion_200/executed/paired-results.json) · [summary](scene_expansion_200/executed/summary.json).

![Matched40-frame comparison](scene_expansion_200/executed/paired-comparison.png)

## Verification, interpretation and handoff

The Off/old-On reruns reproduce the accepted previous results with maximum absolute discrepancy `0.0` and identical accepted/update counts. Old classifier metrics on the original480-frame populations also reproduce exactly. Acquisition identities/hashes,10,000 unique camera and LiDAR records,250 training scenes, scene isolation and frozen model/config hashes passed essential checks. No architecture/parameter search or new diagnostic experiments were added.

Across12 trajectories, mean final errors Off/old-On/new-On are 0.517841° / 0.545672° / 0.579349°. Improved counts are 9/12 / 7/12 / 6/12; zero-update counts are 0 / 2 / 2. These are descriptive results on the fixed small benchmark, not a statistical superiority claim. The new checkpoint improves clean enlarged-test balanced accuracy from59.70% to61.34% and original-test balanced accuracy from59.67% to62.98%, but worsens mean final calibration error versus both Off and old-On in both online groups. Reduced accepted-frame/update counts accompany this result; no causal attribution is claimed. Keep **Preselection Off** as the primary frozen calibration baseline and retain both classifiers for reproducibility. No threshold adjustment or further ablation is proposed.

The original CPU was stopped and independently GET-confirmed **EXITED**. Elapsed compute upper bound 3082.08s; estimated cost upper **$0.05137**, below the explicitly authorized3h/$0.18 cap, excluding existing storage and not a final invoice. Original150GB network volume retained unchanged. [Verification](scene_expansion_200/executed/verification.json) · [cleanup evidence](scene_expansion_200/executed/cleanup.json).

All new results remain local; GitHub was not modified. Already-published historical reports: [official baseline](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/85f489a840a65bacbbe139b9781fc062faac58e0/docs/ocamo/RESULTS.md), [full-method reconstruction](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/85f489a840a65bacbbe139b9781fc062faac58e0/docs/ocamo/FULL_METHOD_RESULTS.md).

**Stop after this requested extension and evaluation.** Keep both classifier checkpoints and the unweighted Off baseline frozen. No further training, OCaMo ablations, deployment or robustness implementation was started.
