# SGR development execution status

The F4 cohort covers all 24 Validation trajectories, all 960 frames and all five bias tolerances. Across the 4,800 reconstructed cells HiGHS reported success and Clarabel reported Solved. The original executable identity remains unavailable. The reduction is evidence for numerical reconstruction, with complete candidate-library equivalence pending.

| Bias (degrees) | Max absolute gamma difference | Max secondary mean-square difference | Max weight difference |
|---:|---:|---:|---:|
| 0 | 2.513e-11 | 5.288e-9 | 6.351e-4 |
| 0.01 | 2.274e-12 | 4.883e-11 | 1.371e-8 |
| 0.05 | 2.274e-12 | 4.035e-12 | 1.218e-9 |
| 0.1 | 9.095e-13 | 8.626e-12 | 2.738e-9 |
| 0.25 | 9.095e-13 | 1.369e-12 | 6.004e-10 |

The archived working point is 0.01°. The 0° frontier has larger weight and held-out discrepancies and remains in the numerical table. The existing five real shared-bank comparisons at 0.01° have a largest absolute Loss difference of 5.844e-9. Each additional bank needs matched feature and candidate identities and an equivalent SO(3), near/far and tie-set comparison.

The independent E1 archive worker measures GT-centered response norm and energy, restoring and adverse mass, Oracle intervention and weighted response, zero responses and net response fidelity. Two complete Train and two complete Validation tracks passed independent readback. Measured worker times were 76–81 seconds and 33–34 seconds per track, respectively. The persistent queue covers the remaining eligible archive-component trajectories independently of F4. The complete E1 protocol still requires the remaining pose, physical, and candidate-bank branches.

F4 validation reduction is at `s3://ocamo-research/projects/ocamo/sparse-geometric-response/SGR_F4_VALIDATION_REDUCTION_8e71d94bca04.json`. Its SHA-256 is `8e71d94bca042782e954b4c225cdb9d0ceec9b75c41dc294b5542435248f1984`.

The E1 current status is at `s3://ocamo-research/projects/ocamo/sparse-geometric-response/controller/E1_ARCHIVE_LATEST.json`. The pointer identifies an independently read-back immutable checkpoint. Historical Test remains locked.

## Full F4 Validation disposition

F4 is admitted as `RECONSTRUCTED_F4_NUMERICAL_ORACLE` at the main δ=0.01° working point. All 120 banks retain the same minimizer, near/far preference, and tied set, at 0.5°, 1°, and 2°, under the common Phase IV tolerance. Rebuilt banks retain identical scoring inputs within each comparison. The largest same-candidate Loss change is 5.884e-7 at δ=0.01°. The auxiliary δ=0 change is larger (2.319e-3), with the same discrete classifications on these finite banks. The numerical and geometric results do not establish original executable source identity or equivalence outside the observed finite libraries.

Acceptance SHA-256 `d62f6c4eadba5d9726c873bf54d53f95696f8123e087999c169cab875610ddab` for `s3://ocamo-research/projects/ocamo/sparse-geometric-response/SGR_F4_VALIDATION_BANK_ACCEPTANCE_d62f6c4eadba.json`.

The GT-centered E1 numerical queue, the GT-selected local LP/QP Validation component, and the shared F4 bank queue have closed. The four-legal-pose E2 queue and the newly admitted native and scale-matched subset F4 queue advance independently. The graph enumerates all 15 families and distinguishes accepted components from complete families. E2 selection has not been frozen. Historical Test remains locked.
