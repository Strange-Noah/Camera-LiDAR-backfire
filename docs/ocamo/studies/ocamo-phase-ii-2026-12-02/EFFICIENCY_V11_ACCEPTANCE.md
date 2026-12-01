# Efficiency v1.1 acceptance and recovery

2026-12-01, Asia/Shanghai. Acceptance CPU Pod `[provider identifier omitted]` reached its work cutoff and returned `EXITED` at 01:58:24. A later provider read confirmed that the Pilot, original formal CPU Pod and acceptance CPU Pod were all `EXITED`. The original formal Pod stopped at 00:56. The GPU preflight found no eligible L4 stock, and its follow-up found no available EU-RO-1 entries. No GPU Pod was created.

## Line A

The exact X0 cache covered all 84 Train and 24 Validation tracks. It took 554.85 s to stage 20.50 GB, with a median cache read of 86.74 ms. In a replay of all 24 Validation tracks, frozen selection agreed on the original and revised paths. Median Validation computation per track fell from 807.97 ms to 48.67 ms.

The original RC1 checkpoint finished at epoch 15 and was preserved. A separate checkpoint restored it under the candidate and completed epoch 16 with 84 updates and 24 Validation tracks. Epoch time was 98.97 s and the complete resumed entry point took 110.36 s. The new full-epoch rate is approximately 4.6–5.1× the old 451–503 s/epoch observed rate.

Xnew materialization completed all 108 Train and Validation tracks in 1,457.49 s. Both exact caches lived on disposable Pod storage. Their build receipts and scientific outputs are durable, and a new Pod must rematerialize scratch before using the cache. Isolated matched CPU median single-track updates were 0.9073 s for G0-X0, 0.9236 s for R-Xnew and 0.9269 s for C-Xnew. No matched GPU timing exists. The command that would start subsequent formal A3 cells reached RunPod after the CPU Pod exited. The latest accepted G0-X0 result is epoch 16. R-X0, the rest of A3, A4 and conditional A5 remain open.

## Line B

The single-job, one-thread CPU benchmark covered 108 development tracks and 4,320 observations. Original tracker P95 was 16.010 ms for kernel-ready work and 161.928 ms with archived preparation. The approved freeze keeps these two boundaries separate. The allocation fractions are 0.1, 0.25, 0.5 and 1.0 of the preceding observed interval, using a declared 0.5 s first interval. Raw sensor extraction is outside both measured boundaries.

The isolated RAEE comparison included 864 paired cells. Counting preparation, RAEE was faster in 2 cells. Median visibility-only speedup was 0.885–0.910× across tested radii. These are measured development outcomes, with no candidate removed from the formal protocol.

On a virtual clock with the exact real objective, Powell restored its frame-21 incumbent and reproduced all later incumbents and request counts. A replay test initially hit a floating-point tie at an exact virtual operation boundary. Moving the test allowance half an operation away from that tie yielded equivalent recovery. The actual hardware budget remained frozen. In the 40-frame monotonic-clock check, the persisted incumbent was reloaded exactly. The run registered 36 quota-boundary stops, 2 slot overruns and 1 missed next arrival, with 3,024 objective calls. This covers warm-start state reload at an operation boundary. Native optimizer internals and the region tree still require recovery acceptance. Formal real-time B2/B12 have not opened.

The legacy fixed-FEU comparator resumed from 38 tracks with receipts and ended with 48, of which 47 completed both B02 and B05 for every scheduled setting. The cumulative receipts include 955 accepted B02 cases and 2,864 accepted B05 cases. All 19,440 original-evaluator development cases remain available. The remaining fixed-FEU cells can resume from the per-case directories on the original volume.

## Cost and recovery

The acceptance Pod posted $0.31611. Across all three Phase II Pods, RunPod posted $1.10824 and elapsed-time accounting gives a cumulative upper estimate of $1.13557. Remaining authorization is $13.86443, and prepaid balance at the provider readback was $3.80162. The existing network volume's standing fees are separate.

At the measured rate and $0.32833/h, G0-X0 would take approximately 49.5 minutes for 30 cached epochs, plus 9.2 minutes to materialize X0 on a new Pod, or roughly $0.32 total. The remaining 14 G0-X0 epochs project to 23.1 minutes after scratch is ready. The 1,170-epoch train planning scenario, less the 16 committed epochs, takes about 15.9 Pod hours with two effective workers at the measured epoch speed, around $5.21 before cache staging, numerical gates, evaluation differences and Line B. This is a sensitivity calculation. Parallel efficiency and full Xnew epochs remain unmeasured. A single eight-cell B12 allocation over 216 tracks consumes about 9.36 sequential replay hours before overhead. Current prepaid funds cannot cover the measured-rate full-training scenario alone.

Recovery root on the existing volume is `/workspace/results/phase-ii-formal/ocamo-phase-ii-formal-1796049877/efficiency-v11/ocamo-efficiency-acceptance-1796058026`. Use `A-G0-X0.pt` (SHA-256 `c91d61417bf316b84399bb315f8e4910b02dbff3224aebae0580854da353fc24`), `A_RECOVERY_GATE.json`, `A_RESUMED_EPOCH.json`, `B_BUDGET_FREEZE.json`, `B_RECOVERY_LIVE_SMOKE.json`, and `B2_FEU_RECOVERY.json`. The candidate archive is in the parent `efficiency-v11` directory. [Structured closeout](records/line-a-execution-and-stop.json) · [Frozen GitHub base](https://github.com/Strange-Noah/Camera-LiDAR-backfire/tree/1c8191b73eedd34561733a2536c5ff2b463bbba8) · [Authoritative cloud handoff](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/1c8191b73eedd34561733a2536c5ff2b463bbba8/docs/ocamo/studies/conditional-audit-optimization-cloud-2026-11-27/CLOUD_HANDOFF.md)
