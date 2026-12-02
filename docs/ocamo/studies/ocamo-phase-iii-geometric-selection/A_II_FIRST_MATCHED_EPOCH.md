# Phase III · First matched formal architecture epoch

All four architectures completed 84 ordered train updates, 24 Validation trajectories, and 960 Validation frames. Checkpoint SHA-256 values match the durable per-architecture acceptance receipts. N0 first populated the shared input cache. Its full warm measurements come from epoch 2. The other arms measured epoch 1 after the cache was populated. Timing includes checkpoint writes between track updates. Validation elapsed starts at the final training receipt.

| Architecture | Warm train epoch (s) | Tracks/min | Loader median / P95 (s) | Full Validation (s) | Validation cache |
|---|---:|---:|---:|---:|---|
| N0 | 118.8 | 42.43 | 0.651 / 0.827 | 434.0 | first validation pass |
| N1-medium | 201.2 | 25.05 | 0.667 / 0.799 | 52.0 | shared warm validation cache |
| N2 | 470.1 | 10.72 | 0.661 / 0.839 | 74.0 | shared warm validation cache |
| N3 | 150.5 | 33.48 | 0.649 / 0.841 | 55.0 | shared warm validation cache |

Cache identity validation passed 84/84 Train keys and 24/24 Validation keys. Each entry contains all 40 frames. Train entries occupy 21.33 GB. The warm timing population includes all 84 distinct Train ordinals per architecture.

## Direct weight learning

| Architecture | R loss first → last 21 | True hard minimum first → last 21 | Saturation first → last 21 | Gradient L2 first → last 21 | Validation signed strength |
|---|---:|---:|---:|---:|---:|
| N0 | 0.0878 → 0.0421 | -0.8954 → -0.4505 | 0.00 → 14.64% | 0.0674 → 0.0374 | 0.00292277 |
| N1-medium | 0.0871 → 0.0450 | -0.8246 → -0.4418 | 0.07 → 35.13% | 0.0478 → 0.0476 | 0.00315303 |
| N2 | 0.0487 → 0.0429 | -0.0906 → -0.0004 | 23.89 → 31.93% | 0.0639 → 0.0001 | 6.06798e-07 |

| Architecture | Updates with exactly zero gradient | Validation frames with zero effective mass | Validation flat frames |
|---|---:|---:|---:|
| N0 | 0/84 | 0/960 | 0/960 |
| N1-medium | 7/84 | 0/960 | 0/960 |
| N2 | 33/84 | 923/960 | 936/960 |

N2 decreases R from 0.04870 to 0.04293 and its training hard minimum approaches zero. The Validation checkpoint has 936 flat frames and 923 frames with zero true-effective mass. Its mean held-out signed strength is 6.07e-7, versus 2.92e-3 for N0. This establishes response collapse for the epoch-1 N2 checkpoint even though total mass remains valid. N2 records 33 zero-gradient updates and its last-21 mean gradient is 5.29e-5. N1-medium has seven zero-gradient updates and its Validation checkpoint retains responsive weights across the full population.

Signed strength is the mean absolute frozen signed loss change on Validation. The current formal worker retains this strength for each Validation frame. Per-update training strength is unavailable for the already accepted run. The recovery worker can add that detached statistic prospectively, alongside true-effective mass and N3 odd/even prediction MSE. Earlier training values remain absent. The first/last 21 summaries compare different tracks in a shared order. The raw series and within-epoch correlations support descriptive comparisons and do not isolate a causal saturation effect.

For the Stage S free weights in W0, assigning the continuous teacher weights gives exactly zero R loss and R is nonnegative. The 500-step free fit remains a finite optimization result. N0, N1-medium and N2 differ in representation and in optimization dynamics. Matched updates, observed gradients, the free-parameter reference and the later accepted checkpoints help diagnose those effects. A single epoch cannot isolate architecture ceilings or establish convergence.

## N3 response, solver and true geometry

Full Validation inference on the hash-verified N3 checkpoint gives odd RMSE 1.66727, even RMSE 21.2059, sign accuracy 53.9337% and frame-balanced prediction MSE 1161.79.
The 16-step predicted-space solver gap has median 0.191236 and P95 0.285466. On the true response, held-out hard minimum is -5.15944, mean absolute signed strength is 0.0181522, and signed correctness is 56.997%. The solver gap pertains to the predicted response matrix. Oracle teacher quality is measured by the independent shared-bank SO(3) evidence.

## Runtime and continuation

At USD 0.112778/h including the temporary disk estimate, the Stage A 30-epoch forecast is 10.15–13.37 Pod-hours or USD 1.145–1.508. The range uses the realized first epoch plus 29 measured warm rounds, using the observed 34-second N0 epoch-2 hot Validation for the point forecast and replaying its 434-second cold-start cost in each round for a stress scenario. The N3 inference check was armed after warm training, so it could overlap the epoch-2 Validation window. Completion at the current rates is forecast for 12-03 04:17–12-03 07:30 Beijing if the necessary authorized lease time is available. This point-in-time forecast excludes later shared-bank scoring, seed runs, and Stage V/X; their measured rates depend on accepted Stage A results.
The current working lease projects 12–16 complete matched epochs at these rates. Remaining compute after that lease is estimated at USD 0.476–0.839. The estimate assumes preserved warm cache and optimizer checkpoints.
The current run continues with its approved deadline and independent guard. Each accepted result retains a durable checkpoint and all four arms advance in matched epoch order. Stage V begins after the frozen Stage A selection and reuses W0 + hard projection. Stage X compares Xphysics and Xnew after the architecture, projection and feasible set are selected. Early training results create no additional cells.

[Raw matched epoch and hot timings](results/real-execution/matched-epoch-01-index.json) · [Runtime and correlation table](results/real-execution/matched-epoch-01.json) · [N3 full response validation](results/real-execution/n3-response-validation.json) · [Direct training curves](results/real-execution/matched-epoch-direct-curves.png) · [N3 training curve](results/real-execution/matched-epoch-n3-prediction.png) · [Recovery](A_II_FORMAL_ADMISSION.md)
