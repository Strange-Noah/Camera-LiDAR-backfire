# Line B · B2 independent Test

All 2,592 frozen cells completed on CPU3M (108 trajectories, 18 scene clusters, four physical inter-frame resource shares and six arms). Each matched run used one fixed worker thread. Stable recovery requires five consecutive fresh outputs at SO(3) error ≤0.5°. The restricted mean incorporates unrecovered trajectories up to the observed horizon. CPU5C timing is outside these estimates.

| Share | Arm | Stable / 108 | Restricted recovery s | Final median ° | Quota | Slot | Next arrival |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.1 | `current--SchaulFixed` | 38 | 16.690 | 2.32611 | 8 | 8 | 6 |
| 0.1 | `current--Schaul` | 86 | 12.382 | 0.00632 | 2748 | 3222 | 12 |
| 0.1 | `prefix--Schaul` | 0 | 19.452 | 2.95495 | 3545 | 3565 | 3448 |
| 0.1 | `current--BOBYQA` | 106 | 4.515 | 0.00466 | 3418 | 3517 | 21 |
| 0.1 | `prefix--BOBYQA` | 50 | 11.548 | 0.72262 | 4320 | 4320 | 427 |
| 0.1 | `current--BOBYQA--Grid` | 103 | 6.244 | 0.00485 | 3618 | 3684 | 10 |
| 0.25 | `current--SchaulFixed` | 38 | 16.715 | 2.32611 | 5 | 5 | 5 |
| 0.25 | `current--Schaul` | 92 | 11.156 | 0.00633 | 2399 | 2785 | 22 |
| 0.25 | `prefix--Schaul` | 14 | 18.049 | 2.67351 | 3222 | 3241 | 2420 |
| 0.25 | `current--BOBYQA` | 107 | 4.111 | 0.00528 | 197 | 204 | 4 |
| 0.25 | `prefix--BOBYQA` | 80 | 7.459 | 0.00379 | 4104 | 4106 | 2 |
| 0.25 | `current--BOBYQA--Grid` | 105 | 5.249 | 0.00565 | 942 | 967 | 5 |
| 0.5 | `current--SchaulFixed` | 38 | 16.794 | 2.32611 | 0 | 0 | 0 |
| 0.5 | `current--Schaul` | 84 | 11.494 | 0.00743 | 1261 | 1513 | 16 |
| 0.5 | `prefix--Schaul` | 43 | 15.299 | 0.96568 | 3200 | 3220 | 1077 |
| 0.5 | `current--BOBYQA` | 107 | 3.980 | 0.00517 | 17 | 17 | 5 |
| 0.5 | `prefix--BOBYQA` | 86 | 6.672 | 0.00223 | 3612 | 3616 | 7 |
| 0.5 | `current--BOBYQA--Grid` | 105 | 4.387 | 0.00563 | 128 | 133 | 2 |
| 1 | `current--SchaulFixed` | 38 | 16.953 | 2.32611 | 1 | 1 | 1 |
| 1 | `current--Schaul` | 86 | 11.398 | 0.00648 | 485 | 592 | 42 |
| 1 | `prefix--Schaul` | 75 | 13.275 | 0.00160 | 3071 | 3092 | 91 |
| 1 | `current--BOBYQA` | 107 | 4.099 | 0.00552 | 0 | 0 | 0 |
| 1 | `prefix--BOBYQA` | 94 | 6.092 | 0.00181 | 2992 | 3009 | 19 |
| 1 | `current--BOBYQA--Grid` | 105 | 3.981 | 0.00593 | 4 | 4 | 0 |

## Matched 50% contrasts

| Contrast | Stable recovery difference, pp (scene-cluster 95% CI) | Restricted recovery difference, s (95% CI) |
|---|---:|---:|
| `current--Schaul` vs `current--SchaulFixed` | +42.59 [+30.56, +53.70] | -5.30 [-6.35, -4.25] |
| `prefix--Schaul` vs `current--Schaul` | -37.96 [-49.10, -26.85] | +3.81 [+2.75, +4.90] |
| `prefix--BOBYQA` vs `current--BOBYQA` | -19.44 [-27.78, -12.04] | +2.69 [+1.64, +3.93] |
| `current--BOBYQA` vs `current--Schaul` | +21.30 [+12.04, +32.43] | -7.51 [-9.14, -5.95] |
| `prefix--BOBYQA` vs `prefix--Schaul` | +39.81 [+22.22, +57.41] | -8.63 [-10.67, -6.74] |
| `current--BOBYQA--Grid` vs `current--BOBYQA` | -1.85 [-5.56, +1.85] | +0.41 [-0.47, +1.38] |

The fixed original-style optimizer is an Oracle-Loss control. Comparisons within it and the other five arms isolate resource use, optimizer and objective support. The historical OCaMo system uses a separate Loss/evaluation path.

At 50%, moving from fixed to resource-adaptive Schaul gains 46 recoveries. Changing to BOBYQA on the same current-frame objective gains another 23. Adding Grid to current-frame BOBYQA yields two fewer recoveries and an inconclusive restricted recovery time difference. The development-selected Grid combination was carried unchanged into Test. It is competitive at 100% where its restricted mean is 0.118 s faster and its recovery count is two lower.

At 50%, prefix BOBYQA performs 895,925 objective single-frame evaluations versus 190,194 for current-frame BOBYQA, spends 88.5% versus 14.8% of aggregate slot allowance in worker CPU, and misses 21 additional stable recoveries. Its median final error among track outputs is lower (0.00223° vs 0.00517°), while the scene-paired mean error difference is +0.689° [0.361, 1.123]. This coexistence is consistent with a lower late error on many tracks and a worse tail under a finite-time online objective. The raw records and frozen Curve A/B/C/G are separate evidence for the geometry/compute attribution.

At 50%, output-latency P95 is 22.4 ms for the fixed control, 249.5 ms for current Schaul, 118.7 ms for current BOBYQA, 230.7 ms with Grid and 244.3 ms for prefix BOBYQA. Worker quota, slot overrun and next-arrival miss counts refer to distinct events.

The current snapshot covers B2 online Test. Offline Curve A/B/C/G and B12 have separately tracked admission and completeness.

[Pre-Test freeze](B2_PRETEST_FREEZE.json) · [All absolute and paired statistics](B2_TEST_RESOURCE_CURVES.json) · [Test resource plot](B2_TEST_RESOURCE_CURVES.png) · [Output latency and observed work](B2_REPLAY_ACCOUNTING.json) · [Test replay archive index](test-cpu3m-replays-index.json) · [Development replay archive index](ratios-cpu3m-replays-index.json)
