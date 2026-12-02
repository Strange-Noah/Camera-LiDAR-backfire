# Phase III A-II real execution

The real-data Stage D diagnostic uses the frozen 84 Train and 24 Validation trajectories. The low-cost descriptor diagnostic selects up to 32 features by a stable hash per frame. Stage S uses all features of each selected frame and runs N0, both N1 capacities, N2, N3 and free-parameter controls on three fixed single frames, five frames and one full 40-frame trajectory. The runs use the frozen single-frame teacher-response objective for direct weights and the protocol response loss for N3. Numerical Oracle is the independent continuation control. Real training gates and A-I C+ / effective-domain selection remain open.

The Efficiency v1.1 exact-cache implementation was reused in the continuation. A new cache was materialized on the existing persistent volume with archive, population, response scales, Oracle design and source fingerprints. Three complete tracks passed exact cold versus warm comparisons of response arrays, descriptors, teacher weights and feature identities. The observed first-access range was 17.82–29.93 s and the verified warm range was 0.237–0.467 s. Total cache size for these tracks was 841,425,194 bytes. This receipt covers three complete tracks. A full population cache and matched epoch throughput have separate acceptance conditions.

The original A-I Pod and two bootstrap attempts ended before this continuation. Both bootstrap logs attributed their failure to the ownership of the temporary extracted Git checkout. The extraction now preserves container ownership, verifies the frozen baseline object, and leaves accepted A-I records in place. The working continuation uses the original EU-RO-1 network volume and independent in-container and host-side deadlines.

Persistent restoration starts in the Phase III results namespace at `ocamo-phase-iii-a-ii-1796187406/`. The original A-I checkpoints remain under `ocamo-phase-iii-a-1796152856/queues/`. Stage D and fixed-bank augmentation store atomic track-level records. The Stage S controller writes model and optimizer state every ten updates under `stage-s/`, with per-condition receipts and an exact-cache admission receipt. Only authorized volume users can resolve these relative paths. See [Recovery](RECOVERY.md) and [Formal admission](FORMAL_ADMISSION.md).

- [Stage D source](deploy/descriptor_diagnostic.py)
- [Stage S source](deploy/stage_s.py)
- [Shared-bank supplement source](deploy/augment_frozen_banks.py)
- [Exact-cache receipt](results/real-execution/S_CACHE_RECEIPT.json)
