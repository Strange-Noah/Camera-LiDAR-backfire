# SGR IV · Representative online support comparison

Validation trajectories 000, 006, 012, 018 cover four scenes. All use the same frozen T2 rule. No Historical Test data enter this report. The 132 new trajectory-condition traces supplement historical results. This is a pilot snapshot.

## Confirmation and retention

Each entry gives confirmed count out of four, count of confirmed trajectories later exceeding 1°, and mean final SO(3) error across all four in degrees. The support is privileged and each selected feature has unit weight. A fresh estimate must remain within 1° for five consecutive fresh estimates to confirm.

| OU | 12-call cap | 23.165933 ms | 50 ms |
|---|---|---|---|
| 2.5% | 4 / 0 / 0.051 | 4 / 0 / 0.045 | 4 / 0 / 0.046 |
| 1.25% | 1 / 1 / 3.019 | 3 / 2 / 3.456 | 4 / 2 / 0.476 |
| 1% | 2 / 0 / 2.897 | 2 / 0 / 6.478 | 4 / 1 / 0.409 |
| 0.625% | 2 / 2 / 7.702 | 2 / 2 / 9.913 | 3 / 3 / 10.933 |

## Weight distribution and scale

All nine cells below confirmed on all four tracks. Mean final errors in degrees are descriptive. The fixed-count comparison used 480 calls per trajectory in every arm. OW reuses the prior joint A2 implementation. Preparation and host differences confound direct attribution in the wall-clock columns. The OU and MU results at 2.5% had no post-confirmation exceedance. Scaling does affect the numerical paths.

| 2.5% support | 12 calls | 23.165933 ms | 50 ms |
|---|---:|---:|---:|
| OW | .070 | .061 | .055 |
| OU | .051 | .045 | .046 |
| MU | .075 | .100 | .051 |

These data support evaluating Gate-only. No legal selector or minimum population is established. See [criteria and prior evidence](SGR_REFINEMENT_IV_VALIDATION_PROGRESS.md).

Authorized R2 root `s3://ocamo-research/projects/ocamo/sparse-geometric-response/`

- `SGR_IV_VALIDATION_PARTIAL_33723ea2b350.json` SHA-256 `33723ea2b350959c6bea40f1e290273616812dd899eec6aad3c0636503c74213`
- `SGR_IV_CONTINUATION_9714a861a80b.json` SHA-256 `9714a861a80be53cfb6b1c042c8887d8375879ffd863fadf05672e926212dd67`
