# SGR Validation admission evidence

E2 Top 10% covers 24 Validation trajectories and four poses. The best complete scene-mean MassRecall is probe_dual in each pose.

| Pose | MassRecall | 95% scene-paired gain interval |
|---|---:|---:|
| Initial | 89.82% | 76.63–83.65 points |
| Original OCaMo | 90.32% | 77.13–84.05 points |
| Conditional v1 | 89.55% | 77.40–81.21 points |
| N2 | 87.83% | 75.96–79.79 points |

BOBYQA at the fixed 23.165933 ms kernel-ready budget confirms 0.5° stable recovery on 17/17 available T2 5% trajectories, including the original 16/16. On 14 common trajectories, T2 5%, 10%, and 20% confirm recovery on 14, 10, and 11 trajectories at that fixed budget. The corresponding 2% results are 1, 0, and 0 with 560 effective publications per condition. Mean objective calls per trajectory fall from 456.50, 374.79, and 360.50 to 279.93, 221.86, and 201.64. Archive-to-output produces zero effective publications in the corresponding comparisons. The trace object preserves censoring, per-frame coverage, errors, and call counts.

The E2 scores measure unweighted reference-response importance. T7 estimates Oracle-weighted geometry after selection. Matched legal end-to-end timing, full-population Oracle controls under strict budgets, and the frozen condition coverage are outstanding. Historical Test remains locked.

- E2 matched Top 10% R2 object `s3://ocamo-research/projects/ocamo/sparse-geometric-response/SGR_E2_COMPLETE_POPULATION_MATCHED_EVIDENCE_e49395055783.json` with SHA-256 `e493950557831f8018584d68c9851e6883a826a97ca80f5d4dd706dc4bef78c4`
- Paired trace R2 object `s3://ocamo-research/projects/ocamo/sparse-geometric-response/SGR_ONLINE_PAIRED_VALIDATION_TRACE_3020f6feea50.json` with SHA-256 `3020f6feea5002f409bcba0826881efc79a657584005e0bab6f4aad858261658`
