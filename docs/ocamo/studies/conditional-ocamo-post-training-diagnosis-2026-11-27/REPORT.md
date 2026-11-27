# Conditional OCaMo post-training failure diagnosis

**M2-G remains the model selected by the frozen validation criterion. Its primary failure is attenuation of restoring responses while residual asymmetric bias still dominates wrong descent.** In the independent Test cohort, it assigns **91.80%** of its total weight to features that are outside the valid projection at GT and at every construction and jointly held-out probe. Original assigns **89.31%** and the numerical Oracle **82.33%** to those same features. This structural-zero test is limited to the sampled rotations. It uses no additional projections.

On the 40-observation Test objective, M2-G reduces negative curvature from **22.11% to 10.01%** and improves mean weakest sampled curvature from **−1,256.3 to −57.2 loss/(feature·rad²)**. Mean positive curvature falls from **1,109.6 to 376.3**, mean absolute directional bias rises from **0.825 to 1.066 loss/(feature·rad)**, and wrong descent moves only from **36.48% to 35.32%**. Curvature and bias explain the small net gain together.

## 1. Coverage and frozen comparison

The complete replay covered the nine best checkpoints and the two reference conditions on **84 Train, 24 Validation and 108 Test tracks**, containing **3,360 / 960 / 4,320 frames** and **336 / 96 / 432** cumulative windows. The 38,946,522 feature occurrences retain their original association and chronology. No labels or frames were excluded. All nine best and latest AdamW checkpoint step counters matched epochs × 84. The selected M2-G checkpoint is epoch 21, step 1,764. Its latest checkpoint is epoch 26, step 2,184. The archived candidate bank is 407 poses per Train and Validation track and 416–422 per Test track. Each same-track comparison uses the same bank.

The frozen construction radii are 0.01°, 0.1° and 0.5°. In that order, (s_a) is **62.179 / 54.755 / 34.976 loss/rad** and (s_c) is **30,608.61 / 15,262.62 / 7,268.43 loss/rad²**. The shared (β=(4,1,1)), soft-min temperature **0.1**, and loss-balancing scales (s_W=0.179817), (s_G=0.087647) are unchanged from training.

[Full geometry comparisons, including seven radii and T=1/5/10/20/40](geometry-by-scene.csv.gz) · [Matched track geometry, including Hessian spectra](geometry-by-track.npz) · [Weight MAE/RMSE and Pearson/Spearman](weights-by-scene.csv) · [Coverage](coverage.csv) · [AdamW steps and checkpoint hashes](optimizer-steps.csv) · [Frozen normalization and coefficients](../conditional-ocamo-training-2026-11-27/frozen.json)

## 2. The frozen objective favors the numerical Oracle

Complete-trajectory geometric loss below uses the original equal mix of frame and cumulative components and the original beta coefficients. Lower is better.

| Condition | Train (G) | Validation (G) | Test (G) |
|---|---:|---:|---:|
| Original | 0.11280 | 0.12200 | 0.09826 |
| Numerical Oracle | −0.20746 | −0.22641 | −0.21245 |
| M2-G | −0.01216 | −0.01146 | −0.01036 |
| M2-W | 0.15080 | 0.16576 | 0.13494 |

The Oracle beats M2-G on **216/216** complete trajectories, **36/36** scene averages and **8,636/8,640** individual frames under the frozen construction loss. The four exceptions were in Train. All nine Validation loss replays matched the recorded checkpoint values within (4.03×10^{-10}). On Test, M2-G's raw bias/negative/restoring components were **0.001875 / 0.000518 / −0.018378**, versus effectively **0 / 0 / −0.212452** for the Oracle. The training loss can reward Oracle-quality responses. These results leave open how easily a predictor can realize those weights and whether the objective adequately discourages the weaker learned solution.

[Paired frame and trajectory losses](frozen-loss-by-frame-and-trajectory.csv.gz) · [Individual scene pairs](loss-matched-scene-values.csv) · [Raw, normalized and beta-weighted components](frozen-loss-by-scene.csv) · [Oracle pair counts](oracle-objective-pair-counts.csv)

## 3. Gradient balance and the remaining wrong descent

On the three matched Train tracks used for calibration, M2-G's median beta-scaled component gradient norms at initialization were **0.0110 bias / 0.1127 negative / 0.2046 restoring**. At the selected checkpoint they were **0.1769 / 0.0199 / 0.5167**, respectively. The negative penalty and restoring gradients had median cosine **0.949** at initialization and **0.012** at the selected checkpoint. The bias/restoring cosine was **−0.262** at the selected checkpoint. Frame supervision supplied a median **45.8%** of the signed projection onto the total geometry gradient at selection, versus **54.2%** cumulative. These are matched snapshot diagnostics, not a reconstruction of every optimizer step.

The negative penalty has the smallest measured gradient at selection. Its strong early alignment with the restoring gradient can help explain why negative curvature was suppressed. Raising the smooth signed lower tail can also reduce the overall response. On Test T40 construction probes, M2-G's normalized hard minimum averaged **−0.00349** while the soft-min averaged **+0.02142**. The bias penalty stayed active on all 108 T40 objectives, while the negative penalty was inactive on **46.3%**.

Using the original signed-loss tolerance, **85.5%** of M2-G's wrong-descending Test T40 probes came from positive-curvature pairs, versus **66.0%** for Original. Conditional on positive curvature, a signed probe descended incorrectly **33.56%** of the time with M2-G and **30.89%** with Original. For negative-curvature pairs, the corresponding rates were **51.16%** and **56.18%**. The mean worst-side restoring margin was more negative with M2-G (**−15,093** versus **−12,934 loss/(feature·rad²)**). At the smallest jointly held-out radius, 0.005°, wrong descent increased from **47.02% to 49.39%**. At the other three jointly held-out radii it decreased. These measurements identify asymmetric bias overcoming positive curvature as the dominant remaining failure.

[Training histories](training-history.csv) · [Initial, selected and latest gradients and cosines](checkpoint-gradients.csv) · [Pooled continuous distributions of curvature, bias and margin](paired-probe-distributions.csv) · [Mechanism figure](mechanism-diagnosis.png)

## 4. Weight approximation and geometric sensitivity

| Test condition | MAE | RMSE | Pearson / Spearman | Mean within-frame variance | Effective support |
|---|---:|---:|---:|---:|---:|
| Uniform | 0.234 | 0.619 | undefined | 0 | 100.0% |
| Numerical Oracle | 0 | 0 | 1.000 / 1.000 | 0.395 | 72.3% |
| M2-W | 0.179 | 0.564 | 0.404 / −0.026 | 0.059 | 94.5% |
| M2-G | 0.854 | 1.165 | 0.010 / 0.028 | 1.004 | 51.6% |

M2-W improves ordinary prediction error over uniform, with MAE **0.179 / 0.191 / 0.179** on Train/Validation/Test, but strongly compresses weight variance. Its effective zero/cap fractions are both zero at the frozen (2×10^{-7}) tolerance. Oracle has **4.28% / 3.71%** and M2-G **30.79% / 2.44%**. Among M2-W errors on the jointly unseen probes, the top **1%** of features ranked by construction sensitivity contributes **43.9%** of absolute curvature-error mass and **21.5%** of absolute bias-error mass. For M2-G the corresponding shares are **21.4%** and **21.0%**. Absolute mass sums the magnitude of each individual contribution before cancellation. The tables also report signed alignment with the resulting total error. Sensitivity is the combined normalized construction coefficient RMS, ranked separately within each frame.

Pre-repair visible features are only **10.41%** of Test occurrences but account for **95.84%** of M2-G's absolute curvature-error mass and **88.68%** of M2-W's. For that group, average weights were **0.790** M2-G, **1.620** M2-W and **1.657** Oracle. M2-G assigned average weight **1.336** to the behind-camera group and **0.0037** to the positive-depth outside-image group. The observed shift to structurally zero-response features helps explain attenuation. The decomposition also covers range, planarity and feature-generation mechanisms. Observable group membership describes the allocation without identifying a causal feature rule.

[Weight distributions](weight-histograms.csv.gz) · [Quantiles](weight-quantiles.csv) · [Physical and sensitivity group decompositions](sensitivity-summary.csv) · [Structural-zero weight support](support-test-summary.csv) · [Error concentration figure](teacher-error-concentration.png)

## 5. Archived interpolation and online reference

At Oracle fractions (α=0,0.25,0.5,0.75,1), M2-G's Test construction (G) was **−0.0104 / −0.0720 / −0.1257 / −0.1722 / −0.2125**. T40 jointly held-out wrong descent was **35.32% / 18.94% / 12.47% / 7.23% / 0.05%**, and weakest sampled curvature rose from **−57** to **+1,535 loss/(feature·rad²)**. M2-W showed the same directional trend, moving from **0.1349** to **−0.2125** in (G) and **36.37%** to **0.05%** in wrong descent. These data come from linear combinations of weighted directional responses, algebraically equivalent to interpolating the fixed weights before evaluation. Losses and discrete metrics were recalculated at every point. Test interventions use privileged Oracle weights for diagnosis only. [Loss interpolation tables](interpolation-loss.csv) · [Geometry under interpolation](interpolation-geometry.csv.gz)

| Online reference | Validation final mean | Test final mean | Test median | Test improved / worsened |
|---|---:|---:|---:|---:|
| Original | 4.194° | 3.578° | 2.795° | 84 / 24 |
| Numerical Oracle | 4.013° | 3.018° | 2.326° | 101 / 7 |
| M2-G | 4.286° | 3.517° | 2.798° | 78 / 30 |

The Oracle's paired Test final error was **−0.560°** versus Original (scene-bootstrap 95% interval **−0.743° to −0.371°**). M2-G's corresponding difference was **−0.061°** (**−0.252° to +0.128°**). The online runs used identical tokens, initial angles (Test mean **4.042°**) and perturbations. Each condition had 10 burn-in frames and all **3,240/3,240** possible Test updates. There were **4,320/4,320** Oracle labels and **4,320/4,320** Conditional descriptor records on Test. This is the existing optimizer evaluation, recovered without a new optimizer run. [Coverage by trajectory](online-coverage-by-track.csv) · [Full online summary](online-summary.csv)

## 6. Decision

1. **Objective design.** Oracle interpolation improves frozen loss and held-out margins together. The loss ordering supports Oracle-quality solutions along the tested paths. The learned solution still shows an available shortcut: the weight-sum constraint counts inactive features, and the signed soft-min can improve while absolute restoring strength and the worst-side margin remain weak.
2. **Loss scale and gradients.** The tested gradients do not support a simple negative-penalty dominance explanation. Early alignment between the negative and restoring terms, weaker initial bias gradients and later bias/restoring opposition help explain the observed trajectory. Snapshot diagnostics do not identify the effect of an alternative scale.
3. **Learnability.** Predicting ordinary weights was easier than preserving the contributions of the most sensitive features. Lower weight MAE did not imply low geometric error.
4. **Representation and optimization.** The construction loss gap already exists in Train (**−0.0122 versus −0.2075** for M2-G and Oracle). The frozen runs cannot separate representation limits from the outcome of optimization in the tested predictors.
5. **Generalization.** The average relative advantage is small on unseen data and reverses at 0.005°. Train, Validation and Test all show a large Oracle gap. Holding out scenes alone does not account for it.

This local diagnostic preserves all nine checkpoints, model selection, the Oracle archive and the 150 GB volume. No retraining or paid computation was required. [Acceptance](ACCEPTANCE.json) · [Published OCaMo baseline](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/85f489a840a65bacbbe139b9781fc062faac58e0/docs/ocamo/FULL_METHOD_RESULTS.md) · [Official OCaMo source](https://github.com/moravecj/OCaMo/blob/1ac55de3c0eabb02f155cd44f7481117536c9526/python/inference/ocamo_drift_tracking.py)
