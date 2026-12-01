# Phase II training efficiency audit

2026-12-01, Asia/Shanghai. Phase II v1.0 retains the frozen population, 30 epochs, M2, X0/Xnew features, loss definitions, optimizer updates and Validation selection. The efficiency candidate is staged separately from the active RC1 job.

## Evidence and changes

Historical M2-G ran 26 epochs, selected epoch 21, and took 403.08 s for 2,184 training updates and the 24-track Validation stage each epoch. Its Mac CPU jobs used two threads with up to four concurrent jobs. The 824.59 s figure refers to the nine-job orchestration. The historical path read compact `z.npy`, `ac.npy`, `oracle.npy` and `counts.npy`. Packed historical responses and labels are float32. Phase II training does not adopt that precision. [Frozen Conditional v1 report](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/1c8191b73eedd34561733a2536c5ff2b463bbba8/docs/ocamo/studies/conditional-ocamo-training-2026-11-27/REPORT.md)

RC1 materializes a new track for each Train and Validation visit. Each materialization re-verifies, reads and decompresses 40 Oracle packets and rebuilds descriptors and responses. Xnew additionally recomputes geometric features. Validation constructs feature-wide signed-response matrices in each window and repeats frame calculations for cancellation. G0-X0 logged roughly 451–503 s for its first ten complete epochs.

| Real 184,285-feature X0 track, current Linux CPU | RC1 wall | Candidate wall |
|---|---:|---:|
| Track materialization from archive versus exact cache hit | 2.848 s | 0.066 s |
| Same Validation metrics and selection | 0.661 s | 0.045 s |
| Forward, projection, Loss, backward and AdamW update | 0.498 s | 0.513 s |

This shared-Pod screen matches the deterministic initial model and one real update. Frozen v1 geometry terms and Phase II G0 gave exactly the same scalar objective and matching gradients within the test tolerance. The exact cache preserved X0, labels, feature IDs and response arrays. Predictions, gradients, AdamW state and post-update parameters matched bitwise. The selected Validation tuple was equal. These timings did not separate projection from the remaining M2 forward, or archive hashing and decompression from the rest of track preparation.

The candidate stores lossless source arrays in a disposable cache bound to the deployment manifest, archive, track, population and descriptor mode. It computes per-frame Validation response sums once and combines them over the frozen windows. It falls back to the original arithmetic around comparison thresholds. The training state schema and checkpoint fingerprint inputs are unchanged. The active RC1 G0-X0 checkpoint stays on the original volume. A read-only snapshot from epoch 14 produced a bitwise identical next update on one real track, including AdamW state. Full next-epoch Validation and selection parity remain required before formal promotion.

For R-Xnew and C-Xnew on the same real track, the exact cache preserved all descriptor arrays, predicted weights, gradients, parameters, AdamW state and the C multiplier update bitwise. Archive and descriptor preparation took 6.868 s, compared with 0.070 s for a cache hit. This was a single-track Train normalization screen. It did not change the formal normalization scope.

## Resource implications

A representative X0 cache entry is 197,557,744 bytes. Extrapolating to all 108 Train and Validation tracks gives roughly 21.3 GB before the runtime. Xnew's measured entry was 262,426,814 bytes, corresponding to about 28.3 GB using the same extrapolation. Allocate disposable scratch only after checking size. A 15 GB container disk cannot hold the entire exact X0 cache at this sizing. Existing durable volume space is for results and checkpoints.

A one-track projection gives roughly 70 s per G0-X0 epoch, with a 60–120 s planning range, after a successful cache build. This projects 30–60 minutes for one G0-X0 model plus initialization and cross-version checks. It is not a measured full-population training run. Xnew, the A3/A4/A5 matrix and A-Numerical have their own throughput and acceptance gates. CPU remains the measured platform. The live EU-RO-1 secure quotes were $0.24/h for RTX 2000 Ada and $0.89/h for RTX 4090, both with LOW stock. An isolated CPU benchmark Pod was rejected by the automatic resource review, so there was no incremental charge for that attempt. GPU selection requires matched end-to-end timings with FP64 response and active-set parity, including memory transfers and startup.

Source and runtime receipts are on the original volume under `/workspace/results/phase-ii-formal/ocamo-phase-ii-formal-1796049877/efficiency-v11`. See [CPU/GPU receipt](records/CPU_GPU_BENCHMARK.json) and [resource planning](RESOURCE_PLAN.md).
