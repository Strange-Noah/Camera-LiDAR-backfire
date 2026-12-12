# SGR Validation timing and Full Oracle first readback

Validation trajectory 000 only. Historical Test is locked. All estimates below are conditional on the named execution path and CPU.

## Selector cost on Intel Xeon 2.20 GHz

Median milliseconds over 40 frames per pose. Independent selection includes scoring, ordering and Top 10% slicing. Current Loss and nearest-edge share the frozen evaluator's initial term construction. The single-scale probe uses six perturbations and the dual probe uses twelve. Both also require the center evaluation.

| Pose | Current Loss | Nearest edge | Gradient norm | 0.5° | Dual |
|---|---:|---:|---:|---:|---:|
| Initial | 11.865 | 11.922 | 15.930 | 30.089 | 47.516 |
| Original | 11.741 | 11.805 | 15.850 | 30.006 | 47.123 |
| Conditional | 11.906 | 12.155 | 15.794 | 30.262 | 48.391 |
| N2 | 11.835 | 11.977 | 15.895 | 30.737 | 49.220 |

Both probe medians exceed the 23.165933 ms slot before optimization. Full-population MassRecall differs by 0.026–0.065 percentage points. The original trajectory 000 E2 aggregate lacks ordered-feature hashes and ranked prefixes. Its new timing receipts include those identities, but equivalence to the original per-feature order is pending. Selector freeze requires the complete matched population and the prescribed end-to-end checks.

The [E4 isolated pilot](SGR_E4_BREAK_EVEN_VALIDATION.md) gives 23.58–31.09% lower median objective costs at 90% feature removal. Fixed-slot BOBYQA requires an estimated 16.065 evaluations to amortize selection. The implied cost is 27.082 ms, exceeding the slot by 3.916 ms before descriptor and predictor costs. A deployment timing failure is a valid scientific outcome.

## Privileged kernel-ready replay on AMD EPYC 7B12

Both methods produced 40/40 fresh outputs in each row. The confirmation time is the fifth consecutive valid output within 0.5°. Unconfirmed trajectories are censored at 19.4 s.

| Optimizer | Budget | Full calls | T2 5% calls | Full confirmation s | T2 5% confirmation s |
|---|---|---:|---:|---:|---:|
| BOBYQA | 23.165933 ms | 416 | 585 | 7.853 | 5.921 |
| BOBYQA | 2% | 226 | 320 | censored | 11.852 |
| BOBYQA | 5% | 443 | 610 | 6.353 | 6.371 |
| Analytical Trust | 23.165933 ms | 194 | 451 | censored | 15.520 |
| Analytical Trust | 2% | 83 | 163 | censored | censored |
| Analytical Trust | 5% | 205 | 534 | censored | 15.918 |

For this trajectory, T2 10% and 20% used Intel CPUs, so their 36 comparisons are flagged as hardware mismatches. The 18 same-model pairs cover T2 5% only. More objective calls did not always shorten confirmation. These privileged runs cannot establish legal T7 performance.

## Private R2 evidence

Under `s3://ocamo-research/projects/ocamo/sparse-geometric-response/`, use authenticated reads and verify each SHA-256 before following nested references.

- `SGR_PHYSICAL_TIMING_VALIDATION_bb46ebc30f81.json` — `bb46ebc30f81876664c6d81b4cd54bad5a4cd185afe8bf8241be42b89c997416`
- `SGR_E4_SLOT_BREAK_EVEN_bad91af39e00.json` — `bad91af39e00d2e0510cc2bcc2610f98694ea4c94304652b81b46c1c890b42d9`
- `SGR_MATCHED_FULL_SPARSE_VALIDATION_a797e7b61e86.json` — `a797e7b61e869cb786d08b3c71c2e9f92b5ae86bceaa0eca9bcde9555b472a55`
