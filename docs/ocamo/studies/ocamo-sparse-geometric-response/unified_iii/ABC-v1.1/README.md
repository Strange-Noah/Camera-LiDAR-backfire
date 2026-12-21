# OExCa / SGR ABC-v1.1

[CPU submission pacing and updated queue forecast](Pacing/REPORT.md) · [Host entry](Pacing/paced.py) · [Archive](Pacing/INDEX.json). The active controller now uses paced.py for future CPU claims.

[CPU admission and Train-only GPU pilot](Acceleration/REPORT.md) · [Archive index](Acceleration/INDEX.json). Pilot closed. Production continues on CPU.

[Validation · complete original starts (24 × 5) and partial controlled clocks](Validation_review/REPORT.md) · [Coverage](Validation_review/audit.json) · [Verified R2 registry](Validation_review/INDEX.json). 66 of 936 controlled blocks at this snapshot. Study remains active.

[ABC-v1.1 · complete Train-inner results and first Validation clock block series](C_review/REPORT.md) · [Readback](C_review/audit.json) · [Archive](C_review/INDEX.json). Validation 000–011, original start, repeat 0 only. Full study in progress.

[Train-inner B1/B2 paired results and offline controls](B_review/REPORT.md) · [Archive index](B_review/INDEX.json) · Fixed-work comparisons, full-clock Validation pending.

[Train-fit B1 mining and adaptation](mining_review/REPORT.md) · [Recovery manifest](mining_review/INDEX.json) · Training diagnostics only.

[Train-inner A results and B base fits](inner_review/REPORT.md) · [Private archive index](inner_review/INDEX.json) · Development evidence only. Full-clock Validation pending.

**Registered development study.** No results or scientific acceptance are claimed by this registration. Historical Test stays sealed. [Protocol](PROTOCOL.md) · [Configuration](config.json) · [Dependency graph](task_manifest.json) · [Expected coverage](coverage_expected.json) · [Worker environment](environment.lock.json).

The only applicable protocol has SHA-256 `8ae2937a3eb661b7c26e574bcb3dab14599feee3960c46b578ca011d177dd044`. The previous file name carries no version authority. The baseline is [e63a9e6](https://github.com/Strange-Noah/Camera-LiDAR-backfire/commit/e63a9e632d045d989d7e458dbb19742c3c63ae0d). The registration stores the exact source bundle, including the original contextnet support, core objective and the image-preserving front end. The sensor inputs and all private identities remain restricted.

## Private recovery

Use the approved read-only client to retrieve `s3://ocamo-research/projects/ocamo/sparse-geometric-response/ABC-v1.1/REGISTRATION_502ab189f9b4.json`. Check the 4,022,445 bytes against SHA-256 `502ab189f9b4050420a9f389a68d5537d67b3999586239c27356bbc85e57cf42` before parsing. Verify each member against code_sha256 and files_sha256. Restore inputs, scenes and code as inputs, scenes and workers in the private abc11 control directory, preserve registration and the independently verified publication receipt, and bind the approved owner’s private host template. The entry point is `python3 abc11/src/control11.py start` in the existing control environment. Verify live sessions and reconcile the latest CONTINUATION plus batch records before restarting. A clean installation must never resubmit a previously claimed task. The host requires the existing r2-ocamo profile, OCAMO_ENDPOINT, Kaggle CLI, and the approved control cache. No secret belongs in Git or the worker source. Expiring single-object grants are restricted to private CPU sessions.

Execution depends on availability of the control host for batch transitions. A submitted worker runs independently. Each successful task writes a unique object, downloads it, rechecks the expansion and emits verification evidence. The control plane checks its hash before accepting it. The controller stops for identity or correctness exceptions. No gate depends on favorable scientific outcomes. Only a final independent review can close this study.


## Implementation update · 6ea8cb8933a1

The first session stopped in Papermill before worker startup. The Python 3 kernel metadata and cell identity have been restored. Verify all 14 validation starts and honor the existing guard in C2-Open. Require an accepted handoff before expanding identity jobs. The effective private registration is `s3://ocamo-research/projects/ocamo/sparse-geometric-response/ABC-v1.1/REGISTRATION_6ea8cb8933a1.json` (4023369 bytes, SHA-256 `6ea8cb8933a1ae7985036c8e6bfa8f61c36c856dc9f32d74b783fee9b3c00e31`). It preserves the parent registration and unchanged protocol.
