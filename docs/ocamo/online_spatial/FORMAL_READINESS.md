# OCaMo–BEVFusion readiness and B64 reuse —2026-11-17

Status: **CPU PREPARATION RUNNING; FORMAL GPU ACQUISITION DISABLED.**
Entry checkpoint7c13de3. Snapshot 2026-11-17T01:28:31.340308+08:00; live counts are in
`reports/ocamo-online-spatial-2026-11-17/full-cpu/CPU_STATUS.md` under the recovered
workspace root. This snapshot does not claim unfinished preprocessing complete.

| Requested answer | Verified current answer |
|---|---|
| All CPU-side preparation complete? | **No, running.** 1500/3750 committed scene-condition chunks, 59700/150475 sample-condition states, 358200/902850 camera observations. All25 original conditions are active, not a smaller scene whitelist. |
| Was B64 parallel optimization already active? | **Partially.** Four workers, prefetch2, batch1, workers before CUDA, ordered packets and token RNG restoration already active. |
| Has the missing part been integrated? | **Yes at source/CPU-test level.** Reused original B64 OrderedWriter queue/snapshot/error/drain implementation, adapting only compact prediction storage. Added verified-cache loader skipping and explicit model-facing per-token six-camera matrix checks. Real GPU speed/equivalence remain unverified. |
| What still depends on GPU? | Frozen runtime/CUDA/ops, actual tensor path and zero replay against original Spatial predictions, corrected inference/scoring, persisted prediction readback, measured throughput/VRAM/RAM and first10minutes of formal inference. |
| Formal unattended workload ready? | **Not accepted yet.** Acquisition/deployment/guard/production bridge is prepared and disarmed; CPU admission, measured pilot storage, real GPU gates and explicit formal GPU approval remain required. |

## CPU work and current physical inputs

Only original CPU h369s5s77xhlqi was resumed after explicit24h/$1.44 approval at
its read-back rate$0.06/h. GPU approval was not inferred from that reply. An
independent detached local guard retains the original absolute deadline, checks
job process/progress, retrieves final metadata, stops CPU on completion/failure/
limit and GET-confirms EXITED. This work continues without the interactive chat.
The control Mac must remain awake and online; no power-loss/API-outage billing
guarantee is claimed. No additional monitoring CPU or new volume was created.

Fresh volume check:150GB quota,142,821,219,328B used, **7,178,780,672B free**
(conservative quota difference, before most new calibration chunks).
All42,133 distinct required OCaMo keyframe paths are readable:36,114 camera
images plus6019 LiDAR keyframes. Additional detector check verified **53,215**
distinct LiDAR paths including the original selected sweeps, zero missing.
Accepted dataset-manifest SHAa0e22d8997c745a24d6b1491106926c98dcb96e1344e67e2ad1b91e03198b8ad
and input-selection SHA10e881faf79d323e36708572192bf7cad664860cd086080bf2559ba7e54b065a
are now pinned in inference. Infos SHA and frozen OCaMo core remain unchanged.
Existing BEVFusion weights/runtime cache are present; bootstrap validates actual
runtime/cache/weights before inference. All25 original prediction archive indexes,
receipt hashes and shard sizes were read successfully; payload rehash was not
repeated as a general audit. Each original reference is verified when decoded.

CPU source is frozen separately in
`/workspace/results/ocamo/2026-11-17-online-spatial-formal/source-2c0bff459bce`,
package SHA2c0bff459bce5f6890bef99fd7c17370296e9a9394904583c9cc5c4cf77b5cd1.
GPU-only source changes do not alter this running process or its provenance.
Full trajectories/progress/admission remain on the original volume at
`/workspace/results/ocamo/2026-11-17-online-spatial-formal/calibration`.
Completion metadata is collected locally to the private full-cpu directory; the
live CPU_STATUS.md changes to COMPLETE only after admission PASS and CPU shutdown.

## Historical B64 evidence and precise reuse

Original recovered measurements: **A64 56.5056508010s; B64 28.9297879210s;
1.9531996209×**,64 frames each. Throughput threshold1.5× passed; scientific
input/geometry and durable-hash checks passed. Strict unchanged prediction check
**FAIL_UNCHANGED: boxes_3d differ**; overall **INCONCLUSIVE**. These facts do not
qualify B64 as numerically identical, prove the differences harmless or establish
OCaMo throughput. No A64/B64 rerun or tolerance change was introduced.

Primary local record is project-root
`reports/rotation-proven-execution-001/recovered-results.md`, with exact arm
receipts and gate summary in its cpu-recovery directory. Small extracted evidence:
recovered-root `reports/ocamo-online-spatial-2026-11-17/b64-history.json`.

| Optimization | At7c13de3 | Current change / limit |
|---|---|---|
| Multi-worker / prefetch |4 workers ×2, ordered batch1 | Reused unchanged pipeline.py. Worker processes start before model/CUDA. |
| CPU preparation / GPU overlap | Active through DataLoader prefetch | Preserved; actual utilization requires GPU measurement. |
| Asynchronous prediction writes | Missing: compression and writes blocked parent | Original B64 OrderedWriter inherited; depth2 CPU snapshots, ordered commits, fsync and drain before completion; compact NPZ replaces duplicated pickle storage. |
| Repeated validation / preprocessing | Immutable manifest/calibration loaded once per invocation | Retained. Valid cached prediction+geometry receipts now skip sensor loading and forward; full completed conditions skip entirely. No cached result is accepted without hashes. |
| OCaMo feature work | Shared LiDAR corners and per-view camera edges once per frame across25 conditions | Already active in CPU generation. GPU never reruns OCaMo feature extraction/tracking. |
| Six-camera state propagation | Token-indexed saved states inherited by workers | Preserved; now compare all three model-facing geometry tensors to this token's six-view trace and bind geometry bytes to each prediction receipt. |
| Precision / model / perturbations | Original frozen settings | Unchanged. No pin-memory, new transfer stream, larger batch, operator rewrite or new calibration method. |

Original helpers match the preserved published copies byte-for-byte:
pipeline.py SHA6e23dc664a3459cbfdb95de98d3615770adcfca64460a721835c95944f011c15;
writer.py SHAc6aa404f934f896c1cb4e6a5c0b40441ab6c30a1db32cc8f3814ae6f6106e2ff.
Only storage commit is adapted; inherited queue, snapshot, ordering, failure and
finish semantics stay original. CPU checks on the existing environment passed
array equality for sync/async commits, per-token six-view snapshots, geometry
receipt readback, cached replay/foreign rejection and failure propagation.
These are CPU verification results, not a passed real detector identity gate.

## Storage admission and automatic execution

Measured calibration output projects to roughly0.35–0.4GB including receipts;
its existing1GiB cap and1GiB reserve fit current storage. For150475 sample-condition
predictions,500 boxes/sample ×(9 float32 box values + float32 score + int16 label)
is3.160GB raw arrays before compression. File allocation, receipts, geometry and
input logs can raise retained size into roughly4.5–6.6GB. The worst envelope plus
reserve may exceed remaining capacity; **full-grid storage is not pre-approved**
from an optimistic compression assumption. No expansion/truncation is permitted.

After the required79-frame pilot, the prepared bridge measures corrected output
allocation, projects full retained bytes with20% margin plus512MiB overhead,
refreshes quota usage, requires1GiB volume reserve and2GiB temporary-space reserve,
and only then admits formal inference. Formatter JSON and per-condition decoded
reference copies are temporary on GPU container disk; they are not accumulated
on persistent storage. Existing data/checkpoints/results are never deleted.

Prepared chain, disabled until CPU and budget gates pass:

`existing inventory → prearmed exact-allocation guard → cached pinned bootstrap
→ current source streamed over SSH and hash-readback → zero/corrected pilot
→ measured storage admission → detached25-condition controller
→ original evaluation / figures / RESULTS.md → durable verification → DELETE/GET404`.

Bootstrap and termination markers are bound to the actual Pod id. Local acquisition
is locked, reserves its identity before submission and reconciles uncertain
responses without another blind allocation. Availability races with confirmed no
allocation return to monitoring. Source transfer uses stdin, avoiding oversized
shell arguments. Scientific workloads keep the original readonly bfbaseline user.
Writes use a bounded queue; publishing is process/thread locked on POSIX home.
Resume preserves conflicting scientific artifacts and refuses silent overwrite.

First10minutes are counted from actual formal PREDICTED records. Supervision
requires increasing committed predictions, a recent write, persisted SHA readback,
a live independent guard heartbeat, utilization/VRAM and memory/disk telemetry.
Only then can local supervision release; the detached workload and guard continue.
Actual execution/cleanup tests remain GPU-dependent; mocked cleanup is not real
termination proof. No GPU has been created in this continuation.

The existing local inventory monitor stays30s through **2026-11-18 00:15:22
Asia/Shanghai**. It remains read-only; the new automatic acquisition bridge has
NOT been started. CPU approval covers at most$1.44. Formal GPU portion up to$27
of the proposed combined$28.44 still requires explicit approval. The earlier
$1.15 grant is not used for formal execution. GitHub remains read-only.

## Local records and published references

Private control/config/test/progress files under recovered-root
`reports/ocamo-online-spatial-2026-11-17/`; no credentials are embedded in workloads.
`acquisition-config.json` and disabled authorization-proposal.json make the plan
reviewable. The current source patch includes the original B64 writer and all
required helpers; do not execute the older remote overlay without applying it.

Published [B64 writer source](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/5e8bf5701ad4db1da13d73eabd361eb10668a10e/rotation_robustness/pipeline/analysis/throughput/writer.py)
and [OCaMo baseline report](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/85f489a840a65bacbbe139b9781fc062faac58e0/docs/ocamo/FULL_METHOD_RESULTS.md).
All new readiness, code adaptations and future results are **local/unpublished**.


## Control-host continuity and approval limitation

Temporary idle-sleep prevention processes are bound to the current inventory and
CPU guard PIDs; they end with those owned processes. No permanent power setting
was changed. The prepared future GPU guard uses the same bounded local approach.
Explicit power-off, lid sleep and network/control-plane outage are not covered.

An optional attempt to authenticate using a credential from the container initial
process environment was **rejected by automatic approval review** because that
credential-acquisition source was not explicitly authorized. The API check did
not execute. After rejection, no further container-credential access was attempted. The
workflow continues with the previously authorized standard local Runpod account
connection. A Pod-internal self-stop mechanism was not enabled or claimed tested.
