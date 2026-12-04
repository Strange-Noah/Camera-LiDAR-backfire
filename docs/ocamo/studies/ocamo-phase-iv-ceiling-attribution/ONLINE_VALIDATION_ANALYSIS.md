# CPU3M fixed-slot engineering replay

The same frozen Validation trajectory was replayed under both accounting modes. Each arm received 40 strictly ordered observations. The worker used the frozen N2 W0-hard/Xnew epoch-21 checkpoint and a 23.165933 ms slot. The online observation interface passed no Oracle weights, ground-truth residuals or future feature packets. Geometry for scoring came in after optimization.

| Arm | End-to-end fresh | End-to-end next-arrival misses | Optimizer-only fresh | Optimizer-only next-arrival misses | Optimizer-only last fresh SO(3) |
|---|---:|---:|---:|---:|---:|
| Fixed SGDSchaul | 0/40 | 39/39 | 19/40 | 21/39 | 11.435° |
| BOBYQA | 0/40 | 39/39 | 30/40 | 10/39 | 17.738° |
| Analytical Trust | 0/40 | 39/39 | 30/40 | 10/39 | 10.373° |
| Grid + BOBYQA | 0/40 | 39/39 | 29/40 | 11/39 | 14.423° |
| Grid + Analytical Trust | 0/40 | 39/39 | 30/40 | 10/39 | 12.533° |

All end-to-end arms reached their allowance in the observation preparation stage, before a completed N2 invocation. This path includes archive I/O. In the optimizer-only run, which separately measures and removes preparation and policy cost from its resource clock, actual dynamic learned-policy medians were 231–234 ms. The earlier preloaded archived-descriptor sample found a 34.1 ms N2 forward-plus-projection median. Both point to an end-to-end resource issue on this sample. Policy cost and original Loss work remain distinct.

No arm reached five fresh outputs within 0.5° on this trajectory. The grid arms do not show an independent benefit on this sample. This single trajectory does not establish overall search ranking or the Phase IV ceiling.

The five per-mode worker wall medians are about 19.6 s end-to-end and 34.6 s optimizer-only. A serial projection for the same five arms and both modes on all 108 trajectories is about 8.1 Pod-hours at like-for-like rates, around USD 0.89 before setup and archive overhead. The 2% and 5% schedules, clipped-prefix work, and parallel timing have not been qualified by this sample. A full lease estimate needs those data and representative Modules I and III throughput.

[Raw 400 per-observation rows](ONLINE_VALIDATION_SMOKE.json) · [Numerical summary and SHA-256](ONLINE_VALIDATION_SUMMARY.json) · [Exact deployed replay source bundle](ONLINE_VALIDATION_EXECUTED_SOURCE.tar.gz) · [Provider exit and interim billing](BILLING_AND_PROVIDER_READBACK.json)
