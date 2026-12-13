# SGR Refinement IV · Validation evidence and decision criteria

Historical Test remains locked. These are exploratory Validation comparisons. No architecture has been selected.

## Recovered support and weighting experiment

Four Validation trajectories (000, 006, 012, 018), one per scene, each contribute 40 camera arrivals. All 64 Gate–Weight cells were retrieved from independently SHA-256 checked artifacts. The historical kernel-ready BOBYQA replay includes gate and compaction inside the slot. T2 sorts by the frozen Oracle weight times response norm, retains ceil(pN), and uses either original weights (OW) or one for each selected feature (OU). The historical legal comparator ranks by absolute current Loss. Its Oracle-weight variant is privileged. CPU models vary. The table reports descriptive counts and mean final SO(3) errors in degrees, without pooling hardware latency.

| Support and weight | 5% · 23.165933 ms | 5% · 50 ms | 10% · 23.165933 ms | 10% · 50 ms |
|---|---:|---:|---:|---:|
| T2 OW | 4/4 · 0.020 | 4/4 · 0.015 | 4/4 · 0.254 | 4/4 · 0.010 |
| T2 OU | 4/4 · 0.035 | 4/4 · 0.022 | 3/4 · 2.117 | 4/4 · 1.771 |
| Current Loss + Oracle | 0/4 · 6.737 | 0/4 · 5.459 | 1/4 · 5.727 | 4/4 · 0.038 |
| Current Loss + Uniform | 0/4 · 6.572 | 0/4 · 5.885 | 1/4 · 5.741 | 3/4 · 0.944 |

Five consecutive fresh estimates within 1° confirm recovery. At 10% and 50 ms OU confirms on all four yet finishes with a mean error above 1°. At 5% the favorable privileged OU result does not transfer to the current Loss gate.

## Refinement III completed ES pilot

Each entry reports confirmed trajectories out of four, how many of those later crossed 1°, and mean final error in degrees over all four. The fixed quota is a 12-evaluation cap. Preserve actual counts.

| OW support | 12 calls | 23.165933 ms | 50 ms |
|---|---:|---:|---:|
| 1.25% | 3 / 2 / 5.448 | 3 / 1 / 4.984 | 4 / 2 / 0.462 |
| 1% | 3 / 1 / 0.934 | 2 / 1 / 4.489 | 3 / 1 / 1.436 |
| 0.625% | 2 / 2 / 5.156 | 2 / 2 / 6.608 | 3 / 3 / 5.777 |

## Temporal field

Cold field construction spans 60.89–78.94 ms. At ages 1, 4, 8 and 16 the unchanged field puts the exact winner in the top four on 4, 2, 2 and 3 trajectories respectively. A 256-node seeded update gives 4, 1, 2 and 3. The 1024-node lazy update gives 4, 1, 2 and 2. Current k=3 gives four at each age. Keep B4 on HOLD. No verified amortization relative to sparse exact evaluation. The field times exclude projection and must not be interpreted as deployment latency.

## Prospective population analysis

The pilot was known before this decision rule. Use all 24 trajectories (960 frames, four scenes) and report each budget separately. Compare OW to full OW, and OU to OW on identical support. Require both one-sided 95% upper bounds for paired recovery-rate loss and increased mean final error to be at most 5 percentage points and 0.1° respectively. Resample scenes then trajectories within scenes with 10,000 replicates and seed 1213. Report relapse, censored time and effective sample size separately. Four scene clusters limit precision. Incomplete matches or unstable recovery preclude sufficiency claims.

New runs preselect privileged indices and charge compaction, with exact ten-neighbor queries. MU assigns the original selected mean weight to every selected feature. Historical cost accounting differs, so stratify by implementation and CPU before attributing latency or algorithm effects. In the initial OU 50 ms results for tracks 000 and 006, both confirmed at 0.625% but later exceeded 1° on 15 and 10 fresh outputs, ending at 18.009° and 4.798°. Both finished within 0.03° at 2.5%. The population comparison is pending.

## Legal direct scores

Initial perturbed pose, 160 frames across four representative tracks. Six scores × five ratios × 160 frames give 4,800 observations. The table shows the 5% slice. Costs are means of per-track median shared component times plus sorting on the recorded 2.20 GHz Xeon. Norm reductions and the downstream optimizer are outside these component times. The normalized error compares the unweighted sum of selected response vectors to the full Oracle-weighted sum. An error near one warns against treating high label recall as geometric preservation.

| Score | Precision = recall | MassRecall | Uniform net error | Component ms |
|---|---:|---:|---:|---:|
| Current Loss | .4168 | .3962 | 1.0729 | 11.39 |
| Image gradient | .4437 | .4453 | .9987 | 11.73 |
| Pose gradient | .4445 | .4519 | 1.0150 | 14.40 |
| Curvature | .4345 | .4264 | 1.0807 | 14.37 |
| Gradient residual | .4376 | .4194 | .9908 | 15.29 |
| Regional RMS gradient | .4453 | .4527 | 1.0001 | 15.27 |

The neighborhood uses 32-pixel bins at the current pose. These are direct scores, with no learned Gate claims. The aligned comparison of G0 and G2 remains open.

## Recovery

Use authorized read access under `s3://ocamo-research/projects/ocamo/sparse-geometric-response/`. Check SHA-256 before following each reference.

- `SGR_IV_CONTINUATION_f8e3bde93e66.json` · `f8e3bde93e6647abdefc98d9835ccf1535e2269cb525748633ff82e14ac6036e`
- `SGR_IV_P0_READBACK_f37447f61fad.json` · `f37447f61fadcf374073ac8ccda27d826d5c21c86bc06ddb3b4783bdc6eeb56a`
- [Prior evidence](SGR_REFINEMENT_III_VALIDATION_EVIDENCE.md) · [Kaggle recovery](SGR_KAGGLE_RECOVERY_AND_ACCEPTANCE.md)

Track 006 was recovered by its original batch receipt, with its temporary grant removed. Its historic Kaggle slug returns 404. Provider exit for that individual version remains unverified. Do not resubmit it. The host controller needs access to Kaggle and R2 for subsequent launches. Submitted workers can run independently.
