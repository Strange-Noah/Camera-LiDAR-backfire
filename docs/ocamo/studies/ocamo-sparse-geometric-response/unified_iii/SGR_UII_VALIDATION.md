# SGR UII–III · Validation interim readback

Historical Test remains locked. No Phase III freeze. Development evidence only.

[Baseline](https://github.com/Strange-Noah/Camera-LiDAR-backfire/commit/bb86d6ab178f1759dd48260a7fd981a1b4ad3041) · [private evidence inventory](EVIDENCE.json) · [four-track results](four_tracks.csv) · [paired input effects](contrasts.csv) · [engineering timings](micro.csv)

## Input correction

The original nine gates read XS at 106, with XJ starting at 134 and XV at 164. Their cached inputs include column 162 (missing XJ13), 167 (right image margin), 170 (spectral sensitivity). F2 adds 113–114. F3 adds 138–140. The prior online implementation supplied 164, 169, 172 and for F3 added 140–142. In the tables, `legacy` reconstructs the actual training columns, `designed` reproduces the old online interpretation. G0 used all 194 fields. The historical G2 concatenation used 138–140, so it cannot support a claim that three pose-gradient coordinates were added. No blanket reassignment of other Xnew results.

Fixed-state alignment covers 2880 frame × model × fraction comparisons plus 2880 nonzero reference comparisons. Maximum standardized cache discrepancy 0, maximum logit discrepancy 0. With a common SHA tie rule there are 0 mismatches. Original ID tie resolution alone changes 332 fixed-state selections. All comparisons use ceil(pN) with N taken before preselection. The visible pool is capped by availability.

### F2-MLP · 12 logical requests · representative trajectories

| p | pool | input | confirmed | retained | time-average ° | final ° |
|---|---|---|---:|---:|---:|---:|
| 2.5% | all | aligned | 0/4 | 0/4 | 11.7478 | 17.1687 |
| 2.5% | all | prior online | 0/4 | 0/4 | 14.8086 | 18.5785 |
| 2.5% | visible | aligned | 0/4 | 0/4 | 11.6935 | 17.5177 |
| 2.5% | visible | prior online | 0/4 | 0/4 | 8.9384 | 15.6165 |
| 5.0% | all | aligned | 0/4 | 0/4 | 15.2976 | 17.7495 |
| 5.0% | all | prior online | 0/4 | 0/4 | 16.0411 | 19.2971 |
| 5.0% | visible | aligned | 0/4 | 0/4 | 14.9220 | 18.8012 |
| 5.0% | visible | prior online | 0/4 | 0/4 | 14.2535 | 19.9280 |

The 288 fixed-call main comparisons give 0/72, 1/72, 0/72, 1/72 confirmations in A0, A1, A2, A3. Both positive cells are F1-rank 5% on track 000. Neither holds. Counts are conditions on four repeated tracks. Current-visible Uniform confirms on 3/4 and holds on 1/4. F2-MLP stays at the recovery floor after input repair. At 2.5% the aligned-minus-misaligned time-average contrast is −3.06° on all points but +2.76° on the visible pool. This divergence motivates keeping the full 2×2 design. Under nominal 23.165933 and 50 ms budgets the four-trajectory F2-MLP arms exceed occupied time on 948/1280 and 918/1280 frames respectively. These are precomputed-edge runs and fail strict feasibility.

Positive changes in confirmation and retention favor the intervention. Negative changes in error and occupied time favor it. A zero recovery difference can coexist with different error integrals. Each trajectory contributes once. Randomization seeds are repeated measures. The last observation interval is extrapolated using the trajectory median gap. The A study uses aligned and misaligned inputs under a common execution harness. It does not reproduce the wall clock of a prior hardware generation.

## Engineering checks

| Live model | tree ms | selection ms | initial ms | total through analytic direction ms | hashes median |
|---|---:|---:|---:|---:|---:|
| B0 | 13.100 | 14.972 | 1.343 | 29.905 | 4119 |
| B1 | 13.092 | 6.542 | 1.259 | 21.370 | 0 |
| B2 | 13.175 | 5.830 | 1.233 | 20.577 | 0 |
| B3 | 13.253 | 5.838 | 0.117 | 20.757 | 0 |
| B4 | 13.147 | 5.842 | 0.115 | 19.459 | 0 |

12,000 paired measurements. 0 identity mismatches, 0 weight mismatches and 0 ranking mismatches. Maximum absolute common-candidate Loss change 0. Maximum local direction deviation 0. B1 uses an exact numeric int64 uniqueness check and hashes only an oversubscribed cutoff tie. The physical gather uses sorted row indices. B3 and B4 share the current-pose projection and kernel, then refresh distances for changed poses. The total column includes a local direction computation, including the extra query in B3. It excludes solver completion and publication. This is a paired engineering measurement, not a strict deployment pass.

## Timing and evidence boundaries

The input starts with precomputed image edges and perturbed camera coordinates. Sensor ingestion, image edge extraction and the initial LiDAR transform are absent. The replay charges a fresh tree per frame. The tree-ready time is a duration within that run, not a separately restarted full-budget experiment. A valid incumbent can be recorded before an overrun. Late trials cannot update state. Same-pose fresh publications and pose changes are counted separately. The timing guard in A is 1 ms and does not certify a hard real-time system. A shared tree or pool is never carried across arms.

## Recovery

Read EVIDENCE.json using approved private R2 access. Check each compressed object's byte count and SHA-256 before decoding. The ledger points to each batch's exact source and input identities and verified trajectory objects. Use those executed variants when reproducing a historical batch. The adjacent code is the continuing implementation. With the verified per-batch `i.gz` and `i.verified` files under distinct subdirectories, run `python effects.py <directory>` for the analysis. Source and observation processing are isolated from the post-hoc truth labels in the online decision process. The Training split alone supplies learning and control. Extension, solver, training, final architecture, perturbation, full delivery and resource closure require separate acceptance. No legal winner or minimum deployable slot is established by this snapshot.
