# Phase III real-data execution

The frozen science is unchanged. Execution isolates four A-I queues with distinct frame checkpoint and weight paths.

| Queue | Frozen coverage | Scheduling |
|---|---:|---|
| Core T1 reconstruction, probes and D0–D6 | 480 frames | First. Audit original M receipts and look for aligned weights before solving. Independently certify the physical response, write feature-aligned weights on the original volume, and retain failed feasible evidence. |
| Shared Train candidate bank | 60 fixed frame banks | Uses accepted core weights and verifies hash and feature order. All admissible weight columns see every candidate. |
| Validation comparison | 960 probe frames and 120 banks | Starts after the entire matching Train population completes. A complete Train result may screen a discrete candidate. Formal teacher freeze needs Validation. |
| Effective mass and QP | Separate core-dependent receipts | Does not gate the three preceding comparisons. LP and QP costs are separate. Six constrained variants per pilot frame amplify runtime. |

The current executable implements A-I execution, real benchmarking and an explicit A-I review boundary. Full A-II execution and formal teacher and architecture freeze remain acceptance gates. The controller leaves Historical Test gated while selection and training evidence are incomplete. [Scientific protocol](PROTOCOL.md)

Setup uses an isolated CPU Pod, the original EU-RO-1 volume, separate Phase III paths, the pinned Phase II foundation and the preserved efficiency candidate. It verifies input and candidate hashes, reads original Phase II G0 and Validation receipts, compares the exact evaluator and the original scalar on real points, and interrupts a real worker after a durable frame. On resume, the checkpoint and weight bytes for that frame must be unchanged.

The Pod-local self-stop uses the provider's Pod identity and injected control utility. The independently detached host fallback limits itself to the owned Pod and intervenes at verified closure, an absolute cutoff, low balance or bounded control-plane failure. Science has an earlier hard deadline. The [formal admission receipt](FORMAL_ADMISSION.md) records which independent control path acted, how true worker interruption was verified, and how the same durable run resumed on matched hardware.

[Frame workers](phase_iii/execution.py) · [controller and measurements](phase_iii/run.py) · [independent lease fallback](deploy/lease.py) · [Pod-local stop](deploy/safety.sh)


## Initial real acceptance

The first independent mount verified 480 original M single-frame numerical checkpoint files and their indexed SHA-256 values. The 480 receipts and their adjacent checkpoint directories did not contain a weight file or inline weight field. A 4,571-feature real frame matched the original scalar evaluator at four candidate rotations, and its GT feature loss matched the frozen archive rows. The first queue execution was blocked by a time-module call and the sample checkpoint retained the failure. The next candidate corrects those calls and uses a fresh result namespace so an old failed receipt cannot be accepted by different executable bytes.

One unintended duplicate qualifier started because the launch shell proceeded after a packaging-validation failure. It was independently stopped. The other Phase III Pod was reused. This did not modify the Line B Pod or queue. The owner's updated cumulative ceiling is USD 22. Returning a positive remaining allowance does not override prepayment or the independent stop gate.

The two outstanding Phase II groups were recovered without recomputation. [Phase II G0 and Validation supplement](../ocamo-phase-ii-2026-12-02/line-a/recovered-originals-2026-12-02/README.md) · [real admission receipts](results/real-admission/)
