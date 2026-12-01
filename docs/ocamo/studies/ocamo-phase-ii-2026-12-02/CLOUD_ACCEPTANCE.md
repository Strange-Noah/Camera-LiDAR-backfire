# Phase II v1.0 RC1 cloud acceptance

2026-11-30, Asia/Shanghai. The bounded Pilot ran on one EU-RO-1 CPU Pod. Deployment passed, the runner exited successfully, and RunPod independently returned `EXITED`. Scientific acceptance is partial. The Pilot yielded real solver, training, search, online and recovery receipts. Several Line A acceptance checks remain open.

## Deployment and lifecycle

| Check | Observed evidence |
|---|---|
| Candidate | `phase-ii-v1.0-cloud-pilot-rc1.tar.gz` SHA-256 `3c92176ef2dda49317472e5028d60eea30e24e2838acaff1e970feb3a8d23618`. Embedded candidate SHA-256 `aeac5651f11be54328442e5425117a6552f44aa9595f65681713da7adbd02693`. The cloud checkout resolved to frozen commit `1c8191b73eedd34561733a2536c5ff2b463bbba8`. |
| Pod and storage | `[provider identifier omitted]`, CPU3 General Purpose, 8 vCPU, 32 GB RAM, zero GPU. Mounted existing 210 GB network volume `[provider identifier omitted]` at `/workspace`. The user approved immediate on-mount admission. A scan found 207,378,975,232 allocated bytes, leaving an estimated 2,621,024,768 bytes against the 1 GB gate. The shared filesystem free-space counter describes a different scope. |
| Linux and inputs | Ubuntu 24.04, image `runpod/base:1.0.2-ubuntu2404`. Linux imported Torch 2.13.0+cu130 with CUDA unavailable, NumPy 2.3.3, SciPy 1.16.3 and Py-BOBYQA 1.5.0. The frozen checkout and both archive manifests passed preflight, with 18,442 and 1,113 members. The Pilot reused archived Oracle, descriptor and compact cache assets. |
| Lifecycle | One create request at 17:41:42 and final stop readback at 18:02:05. The same Pod was recovered after setup errors from Git ownership checks and missing GNU time, with a transient host RAM capacity error on start. The wrapper restored ownership and installed dependencies on disposable disk. RC1 and the absolute lease stayed fixed. |
| Incremental cost | The quoted compute rate was $0.32/h and temporary 15 GB container disk was about $0.00208/h while running. Charging the entire 1,222.615 s creation-to-stop interval, including setup downtime, gives a conservative estimate of **$0.10938**. The Pod-filtered daily and hourly billing queries returned no posted records through 18:10:19. The actual posted amount is still unavailable. See `PILOT_RESULTS.json` for the billing readback. The stopped Pod has no compute or container disk charges. The original network volume has its standing charges. |

The durable run root is `/workspace/results/phase-ii-pilot/ocamo-phase-ii-pilot-1796031702`. It holds the solver and training job checkpoints, B-stage receipts, recovery records and Linux environment inventory. The base, RC1 and temporary dependency overlay ran under `/tmp/ocamo-phase-ii-rc1`. GitHub was used read-only.

## Line A

The selection rule was the first manifest-sorted member of the frozen Train pilot cohort. Both lines used `train-scene-01/CAM_FRONT_LEFT/sigma3_seed0`. The runner processed all 40 observations, 184,285 feature rows, and 4,217–4,967 features per frame. It returned the aligned X0/XS/XJ/XV descriptors, missing-value tallies, construction and held-out responses, and an archived common-weight witness for the windows. Archive loading and descriptor work took 9.98 s combined. The materialized descriptor footprint in memory was 143,005,160 bytes. Standalone per-frame generation time and persisted descriptor size were unmeasured.

| Prefix | LP variables / constraints / nonzeros | LP wall / status | QP variables / constraints / nonzeros | QP wall / status |
|---|---|---|---|---|
| T1 | 4,572 / 79 / 29,635 | 0.055 s, accepted | 4,649 / 157 / 54,655 | 5.75 s, rejected at 76 iterations. Solver reported constraint violation above `gtol`. |
| T5 | 22,484 / 83 / 175,409 | 0.111 s, accepted | 22,561 / 161 / 328,463 | 61.60 s, callback stop at 33 iterations |
| T10 | 44,573 / 88 / 362,447 | 0.258 s, accepted | 44,650 / 166 / 680,715 | 60.07 s, callback stop at 7 iterations |
| T20 | 90,072 / 98 / 707,785 | 0.512 s, accepted | 90,149 / 176 / 1,326,387 | 62.18 s, callback stop at 28 iterations |
| T40 | 184,286 / 118 / 1,443,164 | 1.090 s, rejected at primal residual 1.963e-7 | 184,363 / 196 / 2,704,136 | Skipped because the LP input failed the acceptance gate |

The LP acceptance tolerance was 1e-7. The QP uses sparse blocks, with no dense feature-by-feature Gram matrix. A0 process peak was 2,430,728 KiB. The JSON preserves residuals, LP gaps, QP stationarity and estimated QP gaps when available. The retained historical 85-iteration success is prior evidence. The cloud Pilot did not confirm a successful QP under its limits or establish T40 QP sizing.

G0, R, M-hard, M-soft and C completed one bounded real training update each and recorded checkpoint paths and digests. Measured prediction and update took 0.521–0.727 s per track. Complete process wall time was 53.27–58.10 s per variant including preparation and bounded evaluation. Peak RSS was 1,880,164 KiB. These receipts establish execution and finite loss for this trace. They do not certify general C feasibility, original A0-G0 reproduction, full real-data Hessian and projection Jacobian parity under both coordinate conventions, or train-resume equivalence. Independent audits of normalization, leakage and each training diagnostic require separate evidence.

## Line B

- **B1.** Used Oracle row 6 at δ = 0.01°. On one observation, the 0.1°, 3° and 18° runs recorded 96 strategy evaluations across the selected query counts. Observed Loss errors, visibility errors and nearest-distance errors were zero. All sampled candidate minima were above their reported regional bounds. The receipt includes candidate sizes, projected feature counts, nearest-neighbor calls and preprocessing. Standalone region-bound timing was unavailable. Only visibility certification showed a finite break-even in this benchmark, at 15.69 and 25.07 queries for 3° and 18°. No strategy reached a finite break-even at 0.1°. In the 40-frame B12 baseline comparison, enabling RAEE increased metered CPU from 0.282 s to 0.441 s.
- **B1-d.** At the frozen `h = 0.001 rad`, the analytical/finite-difference gradient cosine was 0.98747 and relative curvature error was 4.439. Analytic and FD wall times were 1.82 ms and 6.29 ms. The stability certificate failed and D-Hybrid used FD. The proposed step reduced the original objective by 25.42 on this example. Full development population and branch coverage remain open.
- **B2.** Hierarchical grid, DIRECT and Region-Bounded Search returned completed bounded runs at fixed T5. Powell, **Py-BOBYQA**, and analytical trust region reached the query cap. Py-BOBYQA used 80 logical and 80 physical requests in 0.223 CPU s. Region-Bounded Search performed 75 frame bounds and reported no global certificate. All six methods saved their incumbent and accounting. Paired resume testing was limited to B00.
- **B12.** Six online cells completed 40 observations each. The original SGDSchaul check recorded 280 logical calls, 10 warm-up frames and 30 updates. Each cell stayed within the cumulative budget at every observation and the three paired search paths agreed. The final logical/physical counts were 280/280 for baseline and RAEE-only, 276/262 for B2-only and B1+B2, and 275/231 for the bound control and integrated cell. Each cell's confirmation check reported `unconfirmed`. The receipt establishes causal runner execution and metering on one track. Formal population-wide leakage, state reset and comparison claims require their corresponding checks.

## Recovery

An independent B00 replay restored the checkpoint at frame 21 and finished at frame 40. The maximum rotvec difference versus uninterrupted completion was zero, with identical logical and physical counts and tracker statuses. Replay wall time was 10.08 s. Fixed-prefix and reference jobs retain bounded restart from the job start. The [runbook](RUNBOOK.md) gives the durable entry and [resource plan](RESOURCE_PLAN.md) charges restart work separately.

[Machine-readable Pilot results](records/PILOT_RESULTS.json) · [Historical acceptance](ACCEPTANCE.md) · [Frozen GitHub base](https://github.com/Strange-Noah/Camera-LiDAR-backfire/tree/1c8191b73eedd34561733a2536c5ff2b463bbba8) · [Cloud architecture](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/1c8191b73eedd34561733a2536c5ff2b463bbba8/docs/CLOUD_ARCHITECTURE.md) · [Cloud handoff](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/1c8191b73eedd34561733a2536c5ff2b463bbba8/docs/ocamo/studies/conditional-audit-optimization-cloud-2026-11-27/CLOUD_HANDOFF.md) · [RunPod pricing](https://docs.runpod.io/pods/pricing)
