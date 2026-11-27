# Conditional OCaMo — absolute GT-centered constraints and oracle weights

Completed under the November 26 frozen protocol. The continuous feature archive is local and unpublished. Numerical tables report per-feature-normalized loss and curvature unless marked as the original mean frame sum.

## F2 — GT-centered mathematical characterization

The archive contains **8,640 nuScenes camera observations and 200 distinct CARLA observation pairs**, with 38,946,522 and 703,223 original feature occurrences. It reuses 31 earlier dense records and reconstructs the remaining accepted objective terms with the original projection and edge trees. The maximum absolute scalar-loss reconstruction discrepancy was **1.82e-12**. The previous aggregate-only outputs could not supply individual derivatives, probe responses or full k-nearest-edge memberships. All new original terms retain original IDs and actual projection predicates.

The axis-plus-spherical design has ranks 3 and 6 and respective condition numbers 1.043 and 1.650. For all seven radii, each archive packet contains the signed losses, full finite-scale gradient and Hessian, analytical gradient and Hessian, spectra, bases and approximation diagnostics. Odd/even loss and directional residual vectors are losslessly recoverable using [view_archive.py](view_archive.py). Near-tied eigenspaces are compared through separation-aware projector differences. F2 signed gradient and curvature distributions and projector disagreement are under [results](results).

Fixed-branch analytical positive rank counts at the frozen curvature tolerance, with invalid or unresponsive features included:

| Dataset | Rank 0 | Rank 1 | Rank 2 | Rank 3 |
|---|---:|---:|---:|---:|
| CARLA-static | 571,679 | 3,035 | 128,509 | 0 |
| nuScenes | 35,498,147 | 1,393,106 | 2,055,269 | 0 |

Features can supply complementary constraints along different tangent directions. Signed eigenvalues and the principal-axis records distinguish restoring strength from alignment bias and adverse curvature.

Average per-frame Hessian disagreement in the independent nuScenes cohort, aggregated with equal scene weight:

| Radius | Endpoint event mask | Frobenius disagreement (loss/rad²) | Scenes |
|---|---:|---:|---:|
| 0.005° | 0 | 0.3301 | 18 |
| 0.005° | 1 | 5.263e+05 | 18 |
| 0.005° | 2 | 4.746e+08 | 18 |
| 0.005° | 3 | 7.187e+08 | 18 |
| 0.1° | 0 | 6.452 | 18 |
| 0.1° | 1 | 1.482e+05 | 18 |
| 0.1° | 2 | 1.132e+06 | 18 |
| 0.1° | 3 | 1.505e+06 | 18 |
| 1° | 0 | 2.885 | 18 |
| 1° | 1 | 1.305e+05 | 18 |
| 1° | 2 | 1.57e+04 | 18 |
| 1° | 3 | 1.271e+05 | 18 |

Event mask 0 denotes no checked endpoint change, 1 a nearest-neighbor switch, 2 a visibility transition and 3 both somewhere on the same radius. The mask describes sampled endpoints. Local fixed-branch curvature cannot certify finite-scale agreement in the complete objective. CARLA scales are descriptive for the single source sequence.

## F3 — Observable physical descriptors and feature association

All 39,649,745 mathematical feature occurrences have exact original-row keys for the intrinsic descriptor and the separate pre-repair matching relation. The three original CARLA perturbations refer to the same intrinsic GT-centered mathematics. nuScenes retains the frozen per-scene pre-repair assignment. The coverage table contains 112 dataset, condition and attribute combinations. It encodes missing observations and invalid projections explicitly. No unavailable CARLA object annotations are inferred.

[DESCRIPTORS.md](DESCRIPTORS.md) defines source responses, covariance and spatial variables, original pre-repair nearest-neighbor distances and edge geometry. Offline object and motion records are separately keyed. Matching never uses GT. No group weighting or physical weight predictor was fitted. The full archive exposes the descriptors and labels directly without sensor replay. Predecessor physical grouping remains a descriptive reference.

## F4 — Absolute objective frontier and supervision dataset

All **88,400** primary and, when applicable, secondary optimization cases were executed. 86,782 passed with positive guaranteed curvature. 1,592 had numerical-search or certification failures and have explicit missing labels. Across feasible tolerances, 0 frontier monotonicity violations were flagged by the frozen test. The full table reports every outcome. The original objective was used for context, with no weight feasibility or scientific threshold derived from its response.

Independent nuScenes scene means with 18 frozen possible scenes. Selected counts are frame counts. Construction strength is the optimum over the prescribed constraints. Held-out metrics use set B and the four nonconstruction radii. Rows cover their indicated selected population. Matched comparisons and scene-clustered uncertainty are in the numerical tables.

| δ (°) | Formulation | Selected | Optimal γ (loss/rad²) | Held-out below GT (%) | Weakest held-out curvature (loss/rad²) | Best evaluated error (°) |
|---:|---|---:|---:|---:|---:|---:|
| 0 | analytical | 4,244/4,320 | 3,614 | 10.72 | -8,124 | 0.1057 |
| 0 | numerical | 4,313/4,320 | 970.6 | 0.5509 | 402.5 | 0.01402 |
| 0.01 | analytical | 4,257/4,320 | 3,624 | 14.74 | -8,040 | 0.1168 |
| 0.01 | numerical | 4,320/4,320 | 1,101 | 2.768 | 470.6 | 0.00783 |
| 0.05 | analytical | 4,250/4,320 | 3,645 | 20.98 | -7,998 | 0.1571 |
| 0.05 | numerical | 4,320/4,320 | 1,152 | 9.285 | 550.7 | 0.02376 |
| 0.1 | analytical | 4,250/4,320 | 3,658 | 23.96 | -7,945 | 0.1843 |
| 0.1 | numerical | 4,320/4,320 | 1,167 | 11.89 | 578.6 | 0.04185 |
| 0.25 | analytical | 4,170/4,320 | 3,669 | 26.83 | -8,047 | 0.2141 |
| 0.25 | numerical | 4,320/4,320 | 1,177 | 16.22 | 615.3 | 0.06521 |

The original unweighted descriptive means on all independent frames were **40.55%** below GT and **-9,327 loss/rad²** in the weakest held-out direction. The common candidate bank reports the best evaluated rotation, including archived bounded search endpoints where available. A tied bank or a sparse angular grid cannot identify a continuous optimum. An analytical displacement bound applies to the fixed local model. The numerical construction has a sampled restoring-response guarantee when the radius exceeds twice the permitted directional-bias budget. Both statements are conditional on positive strength and neither extrapolates to every untested pose.

For frames with both formulations selected, the paired difference in held-out directions preferring rotations away from GT was:

| δ (°) | Matched independent frames | Numerical − analytical (percentage points) | Scene-bootstrap 95% interval |
|---:|---:|---:|---:|
| 0 | 4,238 | -10.18 | [-11.1, -9.429] |
| 0.01 | 4,257 | -11.99 | [-12.86, -11.19] |
| 0.05 | 4,250 | -11.7 | [-12.27, -11.11] |
| 0.1 | 4,250 | -12.08 | [-12.61, -11.51] |
| 0.25 | 4,170 | -10.64 | [-11.05, -10.17] |

Analytical γ bounds continuous directional curvature in the fixed local quadratic model. Numerical γ bounds only the finite construction probes. The two magnitudes are therefore reported in the same units while describing different feasible regions. Their actual held-out responses support the paired comparison above.

### Feasibility and cumulative coverage

| Dataset | Formulation | Status | Frames |
|---|---|---|---:|
| CARLA-static | analytical | positive | 910 |
| CARLA-static | analytical | secondary_failure | 90 |
| CARLA-static | numerical | positive | 1,000 |
| nuScenes | analytical | positive | 41,741 |
| nuScenes | analytical | primary_failure | 19 |
| nuScenes | analytical | secondary_failure | 1,440 |
| nuScenes | numerical | degenerate | 26 |
| nuScenes | numerical | positive | 43,131 |
| nuScenes | numerical | primary_failure | 3 |
| nuScenes | numerical | secondary_failure | 40 |

The cumulative result retains the original mean of frame sums and a fixed-feature-count normalization. A full cumulative row requires a selected weight at every constituent frame. The following rows count complete 40-observation tracks.

| Dataset | Formulation | δ (°) | Complete tracks |
|---|---|---:|---:|
| CARLA-static | analytical | 0.0 | 2 |
| CARLA-static | analytical | 0.01 | 3 |
| CARLA-static | analytical | 0.05 | 2 |
| CARLA-static | numerical | 0.0 | 5 |
| CARLA-static | numerical | 0.01 | 5 |
| CARLA-static | numerical | 0.05 | 5 |
| CARLA-static | numerical | 0.1 | 5 |
| CARLA-static | numerical | 0.25 | 5 |
| CARLA-static | original_descriptive | original | 5 |
| nuScenes | analytical | 0.0 | 135 |
| nuScenes | analytical | 0.01 | 143 |
| nuScenes | analytical | 0.05 | 132 |
| nuScenes | analytical | 0.1 | 126 |
| nuScenes | analytical | 0.25 | 80 |
| nuScenes | numerical | 0.0 | 204 |
| nuScenes | numerical | 0.01 | 216 |
| nuScenes | numerical | 0.05 | 216 |
| nuScenes | numerical | 0.1 | 216 |
| nuScenes | numerical | 0.25 | 216 |
| nuScenes | original_descriptive | original | 216 |

Cumulative held-out fractions below GT, in the listed track populations:

- independent, original_descriptive: δ=reference: 36.48% (108 tracks).
- independent, analytical: δ=0.0: 5.684% (80 tracks), δ=0.01: 8.265% (83 tracks), δ=0.05: 11.86% (73 tracks), δ=0.1: 16.72% (71 tracks), δ=0.25: 20.68% (46 tracks).
- independent, numerical: δ=0.0: 0% (106 tracks), δ=0.01: 0.05064% (108 tracks), δ=0.05: 2.604% (108 tracks), δ=0.1: 5.404% (108 tracks), δ=0.25: 10.24% (108 tracks).
- CARLA, original_descriptive: δ=reference: 17.5% (5 tracks).
- CARLA, analytical: δ=0.0: 0% (2 tracks), δ=0.01: 5.99% (3 tracks), δ=0.05: 11.72% (2 tracks).
- CARLA, numerical: δ=0.0: 0% (5 tracks), δ=0.01: 0.1562% (5 tracks), δ=0.05: 2.969% (5 tracks), δ=0.1: 6.562% (5 tracks), δ=0.25: 9.531% (5 tracks).

The numerical oracle produced a lower held-out descent fraction than the analytical oracle at all five bias tolerances in the matched independent cohort. Its scene-average weakest sampled held-out curvature stayed positive at each setting. Analytical construction achieved higher fixed-branch γ while its mean weakest held-out direction remained negative. These results support numerical construction when the validation target is the finite-scale, complete objective.

At δ=0.01°, the median within-frame correlation between the two selected nuScenes weight vectors was **0.584**. Across the 36 scenes, the numerical weights averaged **0.930** below 5 m and **1.066** at 20–35 m after equal scene weighting. These summaries describe differences in the constructed labels. They do not identify range as a causal explanation or establish a transferable feature rule. The within-frame and pooled tables expose associations separately.

The associated supervision data preserve the entire analytical and numerical tolerance grids. Missing labels distinguish infeasibility and solver failures. Observable attributes have separate pooled and within-frame summaries, and the scene-level results use clustered uncertainty for nuScenes. CARLA observations and windows are descriptive. These are privileged calibration labels for subsequent fitting, subject to recorded solver availability and finite-probe coverage. This run did not evaluate generalization of a learned predictor.

[Absolute frontier figure](results/F4-absolute-frontiers.png) · [Per-frame frontier](results/F4-frame-frontier.csv.gz) · [Trajectory table](results/F4-trajectory.csv.gz) · [Matched formulations](results/F4-cohort-paired.csv) · [Physical association](results/F4-pooled-associations.jsonl.gz)

The temporary CPU was deleted and independently confirmed absent. The original 150 GB volume was verified at closeout. Estimated incremental computation was **$2.2015** plus **$0.0096** temporary disk. The dense local packet archive occupies **43.20 GB**. One transient connection failure was resolved by reconciling verified SHA-256 transfer receipts. Production computation continued from its original controller. [Resource record](resources.json) · [Replay and handoff](HANDOFF.md)
