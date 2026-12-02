# Phase III · A-II formal Stage A admission

| Setting | Value |
|---|---|
| Teacher / domain | Continuous Numerical Oracle, W0 |
| Observable input / temporal support | Xnew, independent T1 frames |
| Direct output | N0, N1-medium, N2, hard projection, response imitation |
| Separate solver control | N3, balanced response supervision and explicit 16-step mirror iterations |
| Training protocol | 30 epochs, 84 track updates per epoch, 40 equally weighted T1 losses per update |
| Optimization | AdamW, learning rate 0.001, weight decay 0.01, seed 20261127 |
| Development validation | All 24 trajectories and 40 frames each per epoch, held-out probes retained |
| Current lease | EU-RO-1 CPU3M, 2 vCPU, 16 GB, one fixed worker thread, USD 0.11/h compute |
| Stop limits | Work deadline 00:04:12, in-container stop 00:06:42, independent host stop 00:08:12, 3 Dec Beijing |
| Persistent namespace | Phase III results / `ocamo-phase-iii-a-ii-1796206092/` |

Normalization is shared across formal arms and fit on the accepted Train diagnostic samples. Formal updates use the complete feature sets. The Phase II exact cache grows under the existing Stage S cache identity, and the Validation held-out response cache has separate aligned feature-ID checks. Model and optimizer checkpoints persist after each complete trajectory update. Quick Validation writes one atomic receipt per trajectory. The established working lease has independent in-container and host guards.

Startup audit found a pilot-index and normalization mismatch in original N3 step-size qualification. Replaying the qualification on each original Stage S pilot frame with that checkpoint's matching feature transform selects η=1 from {0.1, 1, 10}. The worker resumed the preserved N0 checkpoint in the same instance. N3 had no formal accepted update before the correction.

For recovery, read `A_FORMAL_LIVE.json`, architecture `latest.pt`, per-epoch results and the provider stop receipt from the existing volume. Under a fresh authorized lease, invoke the archived formal worker with that persistent output directory, frozen Phase II baseline checkout, prior namespace `ocamo-phase-iii-a-ii-1796187406/`, exact Stage S source, and new lease deadline. If the previous guard deposited `BUDGET_STOP`, preserve it as the previous-lease receipt before arming the fresh lease. Frozen epoch ordering and optimizer state are reconstructed from the saved offset. Protocol-required later shared-bank checkpoint comparisons and Historical Test remain gated on accepted development results.

[Formal worker](deploy/formal_stage_a.py) · [Environment and source SHA-256](results/real-execution/real-formal-runtime-lock.json) · [N3 pilot qualification](results/real-execution/N3_MIRROR_VERIFIED.json) · [Teacher freeze](A_I_FINAL_FREEZE.md) · [Primary recovery](RECOVERY.md)

The end-of-supervision readback at 18:21 Beijing records 34 accepted N0 track updates and a persistent optimizer checkpoint. Median time per track was 17.53 s including 16.85 s for reading and preparing descriptors and 0.68 s of update compute. This snapshot covers the mostly cold first pass. Full-epoch matched architecture throughput remains pending. [Independent startup readback](results/real-execution/formal-startup-readback.json).
