# A-I shared-bank and Validation analysis

Verified 480 Train core frames, 60 Train shared banks, 960 Validation frames and exactly 120 Validation banks (all five fixed frames for each of 24 tracks), and 480 effective-mass receipts. The numbers below are finite-bank results.

| Split | Arm | Success at 0.5° | Mean SO(3) error ° | Mean competitive far candidates | Mean worst near-tie error ° |
|---|---|---:|---:|---:|---:|
| Train | D0 | 83.33% | 3.1056 | 102.15 | 3.1056 |
| Train | D2 | 83.33% | 3.1074 | 102.60 | 3.1074 |
| Train | D3 | 83.33% | 3.1074 | 102.60 | 3.1074 |
| Train | D4 | 83.33% | 3.1074 | 102.43 | 3.1074 |
| Train | D5-20261127 | 0.00% | 12.5458 | 948.67 | 12.5458 |
| Train | D5-20261128 | 1.67% | 14.5581 | 1022.78 | 14.5581 |
| Train | D5-20261129 | 1.67% | 13.6907 | 933.43 | 13.6907 |
| Train | D6-20261127 | 5.00% | 7.6158 | 669.57 | 7.6158 |
| Train | D6-20261128 | 10.00% | 6.4311 | 665.90 | 6.4311 |
| Train | D6-20261129 | 8.33% | 7.3033 | 688.77 | 7.3033 |
| Train | M | 83.33% | 3.1056 | 102.15 | 3.1056 |
| Train | Oracle | 90.00% | 1.0736 | 53.27 | 1.0737 |
| Train | Uniform | 6.67% | 12.5361 | 1057.73 | 12.5361 |
| Validation | D4 | 80.83% | 3.9958 | 52.89 | 3.9958 |
| Validation | M | 80.83% | 4.0065 | 52.27 | 4.0066 |
| Validation | Oracle | 91.67% | 0.9541 | 12.34 | 0.9542 |
| Validation | Uniform | 12.50% | 11.0432 | 285.19 | 11.0432 |

Validation D4 minus M improves held-out signed-probe correctness by +0.671 percentage points (scene-cluster 95% CI +0.526 to +0.832) and finite-bank mean error by −0.0107° (−0.0292 to −0.0010). The 0.5° success rate is unchanged. Competitive far candidates increase by +0.617 (−0.033 to +1.800). Competitive candidates are counts within the frozen threshold, not distinct basins. This does not establish a broad-landscape advantage over Continuous M. Oracle exceeds both by 10.83 percentage points in 0.5° success and by about 3° in mean error. D2 and D3 were fully present in Train; the initial Validation comparison screened one discrete arm, D4. A separate fixed-bank supplement evaluates D2/D3 without changing accepted candidate banks.

Validation D4 direct hard minimum was positive on 941/960 windows; the conservative infinity-norm certificate passed on 290/960. The mean interior absolute-response share on active constraints was 2.05%; mean signed and dual-weighted contributions are separately recorded in the statistics.

## Effective mass

| Constraint | LP accepted | QP iteration cap | Mean QP gap | Mean M minimum | Mean preserved true-effective mass, QP |
|---|---:|---:|---:|---:|---:|
| observable-0.25 | 480 | 480 | 7.14e-06 | 0.086210 | 826.15 |
| observable-0.5 | 480 | 480 | 7.07e-06 | 0.086210 | 873.42 |
| observable-0.75 | 480 | 480 | 1.89e-05 | 0.083891 | 1196.92 |
| privileged-0.25 | 480 | 480 | 7.19e-06 | 0.086210 | 827.34 |
| privileged-0.5 | 480 | 480 | 7.14e-06 | 0.086210 | 923.52 |
| privileged-0.75 | 480 | 480 | 1.81e-05 | 0.084390 | 1356.64 |

The effective-mass floor protects its defined observable proxy when the feasible output meets that floor. The observed and privileged masks are distinct. The QP results are feasible witnesses with unresolved numerical gaps. The accepted effective-mass capsules contain probes and feasible weights, and the missing landscape columns remain a separate real workload.

## Selection

Use the existing Numerical Oracle, continuous W0, as the comparison teacher for the independent A-II diagnostic. The frozen Validation bank does not justify replacing it with M or D4. This records an operational baseline, with the final effective-domain/C+ decision awaiting completion of its separate evidence. Historical Test remains unopened.

[All Validation absolute and paired results, radial probe fractions, and optimization summaries](results/real-execution/a-i-closure-statistics.json) · [Phase III source protocol](PROTOCOL.md).
