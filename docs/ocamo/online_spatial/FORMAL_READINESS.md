# Formal online Spatial experiment — readiness, 2026-11-17

Overall: **NOT GPU-READY; NO FORMAL ACQUISITION AUTHORIZATION.**
Source at entry99cd713; new operational changes local only. Frozen OCaMo baseline,
original Spatial results, evaluation definitions and GitHub remain unchanged.

| Component | Status | Exact boundary/evidence |
|---|---|---|
| Original perturbations / population | PASS (prior verified) | All25 original file hashes and condition identities; saved six Q matrices,6019 tokens/condition; no perturbation RNG regeneration. |
| Original prediction references | PARTIAL VERIFIED | sigma1_seed0 archive and seven handoff files hash-verified/read on volume; remaining24 locations and published hashes recorded, not freshly opened while CPUs stopped. |
| Six-camera algorithm / geometry | CPU PASS; GPU UNVERIFIED | Actual79 samples,474 camera observations; synthetic zero/inverse/independence checks passed. No real detector prediction gate yet. |
| Persisted calibration grid | INCOMPLETE | Two scene chunks,one condition; target3750 scene-condition chunks /150475 sample-condition states /902850 camera observations. Full preprocessing needs paid CPU restart authorization. |
| Inference / paired writer | PREPARED; UNVERIFIED | Frozen runtime/inputs, saved per-frame camera extrinsics, compact per-token hashes; interrupted new writes quarantined, not silently overwritten. No GPU inference executed. |
| Metrics / figures / scientific report | PREPARED; UNVERIFIED | Original devkit/formatter; cached original early/late subsets, full corrected scoring, five-seed CSVs, five figures and RESULTS.md. No invented outputs. |
| Sensor data / weights / dependencies | PRIOR VERIFIED; CURRENT UNVERIFIED | Known volume paths, exact frozen weights/runtime. Both CPUs GET EXITED; physical filesystem inaccessible without restart. No inference that data are missing. |
| Storage | UNVERIFIED for full grid | Prior conservative free7.333GB before138.584MB reference extraction; not a fresh free-space measurement. Need fresh quota and pilot output sizes; no expansion/deletion of old data. |
| Detached controller / resume | PREPARED; NOT ACCEPTED | production.py writes progress, per-condition digests and resume skips, periodic persistence/telemetry, readback proof and termination request. Local permission/budget tests and syntax passed; real invocation remains untested. |
| Independent cost / deletion guard | PREPARED; NOT ARMED | lease_guard.py requires formal grant and exact creation receipt; GET404 confirms deletion of only owned new GPU. Local control host must remain awake/online. No claim of power-loss or API-outage billing guarantee. |
| Durable inventory monitor | RUNNING READ-ONLY | Local detached watcher every30s; heartbeat verified repeatedly. No paid CPU monitor; no POST/create/start capability in running monitor. |
| Formal acquisition / deployment | DISARMED / NOT ACCEPTED | Existing grant is two-scene pilot only. Automatic acquisition-to-deployment must be connected and verified after formal authorization and CPU readiness; no autonomous resource creation is enabled. |

## Live resource evidence and spending boundary

Read-only API resource snapshot saved privately at
reports/ocamo-online-spatial-2026-11-16/e2e/formal-resource-read.json.
Original volume p6vb29fmlu:150GB,EU-RO-1. Both CPUs EXITED:
h369s5s77xhlqi2vCPU/4GB,$0.06/h;fc6ypwq4yajvmj4vCPU/16GB,$0.16/h.
No resource started or created in this continuation.
Current catalog quote RTX4090 Secure24GB,$0.89/h; no eligible same-region stock
in the snapshot. Same-region Blackwell4000$0.57/h and4500$0.72/h are excluded
from frozen CUDA11.3 compatibility, not purchased. Other compatibility candidates
must have fresh EU-RO-1 stock, price and zero-prediction gate before use.

Running read-only monitoring is bounded to24h from its launch (deadline below),
continues over ordinary chat interruption, and cannot purchase resources. A Mac
shutdown/sleep/network outage pauses this local service; heartbeat exposes gaps.
Stop by creating the private inventory/STOP file or sending SIGTERM to its PID.

Read-only monitoring deadline: 2026-11-18T00:15:22.570994+08:00 (Asia/Shanghai).


## Proposed new grant — not enabled

authorization-proposal.json remains enabled=false. It proposes:
- Restart only original CPU h369s5s77xhlqi, <=24h /$1.44, to finish all frozen
  causal trajectories, verify storage/data accessibility, then stop it.
- One EU-RO-1 Secure RTX4090, or explicitly accepted Ampere/Ada alternative
  with>=24GB VRAM and price<=$0.89/h; existing volume,30GB temporary container;
  <=30h and GPU+container cost <=$27, whichever cap arrives first.
- Combined new compute cap$28.44, excluding existing storage; no new CPU,
  new volume, expansion, sensor download or GitHub mutation.
- Inventory/acquisition window<=48h after authorization. Pilot zero gate first;
  then full25 corrected grid only on PASS. Failure/budget expiry terminates the
  newly owned GPU; original CPU is stopped, original volume retained.

These are proposed authorization limits, not expected charges or a guarantee of
completion by the cap. Prior measured inference suggests8–24GPU hours before
setup/scoring; CPU~16h was a loose prior-session proxy, not measured full-grid
throughput. New direct first10-minute measurements must update the ETA. Slower
alternative cards may hit the runtime cap before all25 conditions finish.

## Prepared commands and sequencing

1. Under new bounded CPU authorization, stage current source into a new named
   namespace, confirm sensor/runtime/space access, then use the existing generator:

```sh
PYTHONPATH=/workspace/results/ocamo/2026-11-17-online-spatial-formal/source \
 /workspace/staging/ocamo/venv-cpu/bin/python -B -m ocamo.online_spatial.generate \
 --pairs /workspace/results/ocamo/2026-11-17-online-spatial-formal/source/paired-plan.json \
 --manifest-dir /workspace/results/ocamo/2026-11-16-online-spatial/admitted-manifests \
 --infos /workspace/datasets/nuscenes-validation/nuscenes_infos_val.pkl \
 --infos-sha256 b58c90ad6b8067df115be7d97b397f7c81d4a6aac2ed887384928ae88dce464c \
 --output /workspace/results/ocamo/2026-11-17-online-spatial-formal/calibration \
 --output-budget-bytes 1073741824
```

2. Admit all25 full-population trajectories with ops/check_calibration.py. Use
   current source hashes; preserve old two-scene evidence and its source receipts.
   Do not overwrite them to disguise a provenance change.
3. Only after authorization and CPU/storage readiness, connect automatic
   acquisition to the existing pinned-image bootstrap, current source patch,
   independent formal lease guard, and existing79-frame zero/corrected pilot.
   New formal-config.template.json contains exact runtime/data paths. The already
   remote-staged old overlay is insufficient; use the latest private code patch.
4. Once the unchanged prediction gate passes, detached invocation:

```sh
PYTHONPATH=/opt/management:/opt/bevfusion /opt/venvs/bevfusion/bin/python -B \
 -m ocamo.online_spatial.ops.production --config /path/to/activated-formal-config.json
```

This entrypoint refuses an absent/disabled/incorrect scope grant, missing armed
budget guard, incomplete calibration admission or missing pilot prediction PASS.
The controller requests owned-GPU termination after durable completion or failure;
independent lease_guard performs deletion and GET404 verification. The local
control host must stay awake/online throughout until a stronger existing control
host is available; no new paid monitoring resource is proposed.
5. Active supervision starts from actual inference progress, not provisioning.
   Verify10minutes of nvidia-smi/VRAM/host-memory/disk telemetry, persisted token
   receipts, matching geometry and a readback checksum, then update measured ETA.
   Unattended acceptance is **not granted by this readiness report**.

All new work remains local/unpublished. Published baseline:
https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/85f489a840a65bacbbe139b9781fc062faac58e0/docs/ocamo/FULL_METHOD_RESULTS.md.
