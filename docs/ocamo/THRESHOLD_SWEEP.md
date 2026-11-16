# Preselection acceptance-threshold sweep —2026-11-16

**Status: EXECUTED. Both classifiers and the core OCaMo pipeline remain frozen. Results are exploratory, local and unpublished.**

Continued from local6a0157821e98af6920b2b4a05c00e09c2dd30930. Exactly the requested threshold sweep was performed, with no training, dataset expansion, optimizer change, CARLA/support/noise-grid rerun or extra diagnostic experiment.

## Frozen grid and execution

A frame is accepted iff its raw classifier score is **greater than or equal to** the threshold. Lower thresholds are more permissive. The original thresholds remain old **−0.9470189507224769**, new **−0.5729059213735047**. For each model, all seven settings were computed and frozen before any sweep trajectory: original, validation quantiles30/20/10/5/1%, and accept-all. Old scores use its frozen480-observation validation set; new scores use its frozen1,278-observation validation set. Both use the same clean-feature column that set their original thresholds. No online score or calibration error determined any grid value.

[Numerical frozen grid](threshold_sweep/executed/grid.json) · [pre-execution grid hash](threshold_sweep/executed/grid-frozen.json) · [validation score identities](threshold_sweep/executed/validation-scores.json). Accept-all is negative infinity in memory and null in JSON. Different score scales are retained; no equal acceptance rates were imposed.

Same12 trajectories, six frozen scenes,40 genuine observations each, sigma0.5° per axis and seeds0/1. Each setting uses the unchanged short_benchmark.trajectory, dynamic support, Gaussian loss, three-axis optimizer, accepted-frame burn-in and observation order. Off is the accepted frozen reference. Both original operating points and both classifier accept-all limits reproduced the prior **entire per-frame residual histories**, accepted counts and updates with maximum difference0.

Images/LiDAR were prepared only240 times (six scenes×40), shared across both seeds and all settings. Pure feature/score function outputs were memoized without changing their mathematics:480 perturbed-frame feature computations,6,720 feature cache hits;950 score computations and6,730 score hits. The full fixed sweep executed168 trajectories (14 settings×12),6,720 observation evaluations. Numerical result files were frozen before a figure-only symlog-axis rendering adjustment; no trajectory was rerun for plotting.

Improved counts use the existing classify_final definition: at least one valid update and final error below initial by more than1e-8degree. This excludes held/roundoff-only estimates; it does **not** establish practical or statistical significance. No independent post-sweep validation population was used.

## Numerical results across all12 trajectories

| Model / setting | Raw threshold | Validation accepted | Observed accepted | Frames | Valid updates | Zero-update trajectories | Mean final ° | Median final ° | Improved /12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Off | N/A | N/A |100%|480|360|0|0.517841|0.550284|9|
| old_3609 / reference | -0.947018951 | 60.00% | 78.54% | 377 | 257 | 2 | 0.545672 | 0.557066 | 7 |
| old_3609 / q30 | -1.335598851 | 70.00% | 88.33% | 424 | 304 | 0 | 0.558596 | 0.560305 | 8 |
| old_3609 / q20 | -1.726472550 | 80.00% | 93.33% | 448 | 328 | 0 | 0.548936 | 0.550284 | 8 |
| old_3609 / q10 | -2.280681522 | 90.00% | 97.50% | 468 | 348 | 0 | 0.540548 | 0.550284 | 8 |
| old_3609 / q05 | -2.572307498 | 95.00% | 99.17% | 476 | 356 | 0 | 0.526904 | 0.550284 | 9 |
| old_3609 / q01 | -327.971135646 | 98.96% | 100.00% | 480 | 360 | 0 | 0.517841 | 0.550284 | 9 |
| old_3609 / accept_all | −∞ | 100.00% | 100.00% | 480 | 360 | 0 | 0.517841 | 0.550284 | 9 |
| new_10000 / reference | -0.572905921 | 60.02% | 55.83% | 268 | 168 | 2 | 0.579349 | 0.583873 | 6 |
| new_10000 / q30 | -0.764820325 | 69.95% | 66.67% | 320 | 218 | 2 | 0.631626 | 0.675221 | 5 |
| new_10000 / q20 | -1.031875236 | 79.97% | 80.00% | 384 | 280 | 2 | 0.587896 | 0.562113 | 7 |
| new_10000 / q10 | -1.651199465 | 89.98% | 92.50% | 444 | 324 | 0 | 0.535634 | 0.545970 | 9 |
| new_10000 / q05 | -2.209465161 | 94.99% | 97.92% | 470 | 350 | 0 | 0.535643 | 0.550284 | 8 |
| new_10000 / q01 | -2.884834484 | 98.98% | 98.75% | 474 | 354 | 0 | 0.538447 | 0.550284 | 8 |
| new_10000 / accept_all | −∞ | 100.00% | 100.00% | 480 | 360 | 0 | 0.517841 | 0.550284 | 9 |

[Compact numeric table](threshold_sweep/executed/threshold-table.csv) · [all development/final/pooled summaries](threshold_sweep/executed/summary.csv) · [per-trajectory initial/final errors and counts](threshold_sweep/executed/per-trajectory.csv) · [full histories](threshold_sweep/executed/trajectories.json) · [cached online scores](threshold_sweep/executed/online-scores.json).

Compact model×setting grid, each cell **mean final error / accepted frames / improved trajectories**:

| Model | Original | q30 | q20 | q10 | q05 | q01 | Accept-all |
|---|---|---|---|---|---|---|---|
| old_3609 | 0.5457° / 377 / 7 | 0.5586° / 424 / 8 | 0.5489° / 448 / 8 | 0.5405° / 468 / 8 | 0.5269° / 476 / 9 | 0.5178° / 480 / 9 | 0.5178° / 480 / 9 |
| new_10000 | 0.5793° / 268 / 6 | 0.6316° / 320 / 5 | 0.5879° / 384 / 7 | 0.5356° / 444 / 9 | 0.5356° / 470 / 8 | 0.5384° / 474 / 8 | 0.5178° / 480 / 9 |

The finite old q01 threshold accepts all480 observed frames and is therefore equivalent to Off on this population; it is not a nontrivial filtering success.

## Three comparison plots

![Threshold/acceptance/error/update curves](threshold_sweep/executed/threshold-comparison.png)

[Figure A — threshold versus acceptance](threshold_sweep/executed/threshold-acceptance.png) · [Figure B — acceptance versus final error](threshold_sweep/executed/acceptance-error.png) · [Figure C — acceptance versus valid updates](threshold_sweep/executed/acceptance-updates.png). Stars mark original operating points. Figure A uses a labeled symlog raw-threshold axis because the actual old q01 is−327.97113564648186; nothing is clipped or rescaled between models. Accept-all is annotated as−∞ in A and explicitly plotted at100% acceptance in B/C. Connecting lines guide the eye; they are not results at unmeasured thresholds.

## Interpretation — only the four requested questions

1. **Does relaxing the threshold improve recovery?** Eventually, as acceptance approaches all frames, but **not monotonically**. Old mean error first worsens0.545672→0.558596° (377→424 accepted), then falls toward Off0.517841°. New first worsens0.579349→0.631626° (268→320), then reaches0.535634° at92.50% acceptance and Off at100%. Old zero-update trajectories disappear byq30; new byq10. Increasing observations and updates does not guarantee a lower error at every step.

2. **Does the10,000-frame classifier outperform the old classifier at comparable acceptance?** **In limited observed regions, yes; not consistently.** New q10 accepts92.50% with0.535634° versus old q20 accepting93.33% with0.548936°. New q05 accepts97.92% with0.535643° versus old q10 accepting97.50% with0.540548°. Conversely, new q20 at80.00% has0.587896° versus old original at78.54% with0.545672°; near99%, old q05 is better than new q01. These are nearby observed acceptance rates, not forced equal rates or independent validation; raw thresholds/quantiles are not equivalent selection strength.

3. **Is over-rejection the main reason for poor recovery?** There is evidence that restrictive filtering **contributes**: accepting more observations restores updates and eliminates zero-update trajectories, and the accept-all limits recover Off exactly. The sweep does **not establish it as the primary/sole cause**. Errors are nonmonotonic, and changing a threshold changes which frames and update timing as well as their total count; the sweep does not isolate a pure count effect.

4. **Does any nontrivial setting consistently outperform Off?** **No on this grid.** Every setting that rejects at least one of the480 observations has a larger pooled mean final error than Off0.517841°, and none lowers both development and final-group means below Off. Individual trajectories and groups can benefit: old original final mean0.543035° beats Off0.559031° but development0.548309° is worse than Off0.476650°; new q10 final0.557593° is slightly lower while development0.513675° is worse. Such subgroup differences do not establish a general improvement. No threshold is declared optimal or promoted based on these12 historically exposed trajectories. Keep the original frozen **Preselection Off** primary baseline.

## Artifacts, cleanup and stop boundary

Both checkpoint SHA256 values remain unchanged: old `b3b056dbf24c012d1aa0c22458f45a4379c0f003c81805bb86527ed59bd99301`, new `26bbdc9b6b12d6abd20364aac5afc8f7faf716983e5994aa356848019a722c25`. The grid and validation-score hashes were checked locally. [Verification](threshold_sweep/executed/verification.json) · [executed source identities](threshold_sweep/executed/source-verification.json). Original scientific outputs remain untouched.

The user authorized only originalCPUh369s5s77xhlqi,30min/$0.03. It was stopped and independently GET-confirmed **EXITED** after an elapsed upper431.14s. Compute estimate upper **$0.00719** at$0.06/hour, excluding existing storage and not a final invoice. Existing volume retained; no resource creation, data download or storage changes. [Cleanup evidence](threshold_sweep/executed/cleanup.json).

Remote raw results: `/workspace/results/ocamo/2026-11-16-threshold-sweep/executed`. New artifacts and this report are local only; GitHub was not modified. Previously published historical report: [OCaMo full-method results](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/85f489a840a65bacbbe139b9781fc062faac58e0/docs/ocamo/FULL_METHOD_RESULTS.md).

**Threshold sweep complete. Stop here.** Preserve both frozen models and the original baseline; no further training, threshold tuning or additional experiments were started.
