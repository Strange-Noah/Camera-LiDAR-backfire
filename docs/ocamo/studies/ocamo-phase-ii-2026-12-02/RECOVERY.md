# Phase II original asset recovery

The publication is inspectable without cloud credentials. The original restricted assets require authorized access to the existing project RunPod persistent volume in EU-RO-1. Use an already authorized mount with a read-only workflow. Consult the [cloud handoff](../conditional-audit-optimization-cloud-2026-11-27/CLOUD_HANDOFF.md) for access and original archive manifests. This procedure does not authorize compute provisioning. Keep Line A Test out of any Line B process.

| Original asset | Location under the approved volume mount | Hash inventory and evidence |
|---|---|---|
| Byte-exact A Test archive | `results/phase-ii-formal/ocamo-phase-ii-formal-1796049877/efficiency-v11/ocamo-phase-ii-closure-a-1796131867/A_TEST_SEALED_RESULTS.tar.gz` | [Independent seal receipt](line-a/A_SEAL_INDEPENDENT_READBACK.json) |
| All 31 original weights and training resume states | `results/phase-ii-formal/ocamo-phase-ii-formal-1796049877/efficiency-v11/ocamo-formal-a-1796069896/line-a/` | [31 path, SHA-256 and byte-count entries](line-a/A_SEAL_INDEPENDENT_READBACK.json) |
| Original Validation records | `results/phase-ii-formal/ocamo-phase-ii-formal-1796049877/efficiency-v11/ocamo-phase-ii-final-a-1796128525/a-evaluation/validation/*/checkpoint.json` | Aggregate and freeze member hashes in [source digests](line-a/SOURCE_DIGESTS.json). Raw per-track inventory pending independent readback. |
| M certificates, raw solver receipts | Paths are enumerated for all 528 windows | [Source paths and SHA-256](line-a/numerical/M-528-certificates.csv) |
| G0 start payloads | `results/phase-ii-formal/ocamo-phase-ii-formal-1796049877/efficiency-v11/ocamo-formal-a-1796069896/a-numerical-g0/<ordinal>/<start>/checkpoint.json` | [84-run index](line-a/numerical/A0_G0_PROGRESS.json). Payload paths follow the [job source](source/runtime/line-a-formal/g0_direct_audit.py). Payload SHA-256 and contents pending independent readback. |
| Exact efficiency-v11 candidate and protected config | `results/phase-ii-formal/ocamo-phase-ii-formal-1796049877/efficiency-v11/phase-ii-efficiency-v11-candidate.tar.gz`, with colocated checksum | [Formal runtime preflight](line-a/development/PREFLIGHT.json) and [protected config SHA-256](source/protected-config-digests.json). The published alternative indexes carry no raw dataset IDs. |
| Numerical Oracle and restricted metadata | `project-archives/2026-11-27-cloud-migration-v1`, `datasets/nuscenes/v1.0-trainval` | [Primary cloud handoff](../conditional-audit-optimization-cloud-2026-11-27/CLOUD_HANDOFF.md) and [metadata checksums](source/phase_ii/protocol/metadata.json) |

Use the following from this archive directory after obtaining the authorized mount. It verifies the original A seal and model bytes, then optionally checks volume payloads. It only opens files and computes hashes.

```sh
python3 -B verify_archive.py
python3 -B verify_archive.py --volume /workspace
python3 -B verify_archive.py --volume /workspace --verify-m-sources
```

For authenticated reproduction, verify the colocated candidate checksum on the original volume in a scratch workspace and extract only after inspecting the archive member list. Rehydrate the protected files `population.json`, `ceiling_geometry_blocks.json` and `oracle_design.json` from that exact candidate, check their public SHA-256 entries and place them in the disposable checkout's `source/phase_ii/protocol/`. Select the exact frozen base commit and runtime recorded in [PREFLIGHT](line-a/development/PREFLIGHT.json). The score and statistics source is under [source/runtime/line-a-score](source/runtime/line-a-score/). The archive does not supply the private alias-to-dataset map. The original approved evaluation files do.

Do not infer a recovered weight vector from an M scalar optimality certificate. The C+ certificates carry feasible upper bounds, and an independent rehash of per-feature feasible C+ weight vectors is still absent. The local combined checkpoint TAR checksum identifies the accepted transfer bundle, while the individual weight paths are the persistent recovery entry.
