# OCaMo Ceiling Phase II v1.0

2026-11-30 · Code candidate for the existing `noah/ocamo-experiments` branch and frozen base `1c8191b73eedd34561733a2536c5ff2b463bbba8`. This candidate is staged locally. Cloud deployment acceptance is pending.

| Deliverable | Status | Evidence |
|---|---|---|
| Protocol, population, experiment matrix | **FROZEN** | Exact supplied protocol, 36 scenes, 216 tracks, 8,640 observations, and 12 deterministic Train pilot tracks. The former Test remains an exposed frozen replication cohort. |
| A0–A5 | **IMPLEMENTED / UNIT-TESTED** | Line A handoff lists the coverage and remaining experimental checks. The LP/QP example, normalization, capped-simplex, R gradient, Hessian, causality and training checkpoint cases ran on synthetic inputs. |
| B1 / B1-d | **IMPLEMENTED / SYNTHETIC-PASS** | RAEE bounds and exact candidate comparisons, analytic derivatives, and the archived PaperTracker replay on synthetic geometry. |
| B2 / B12 / reference | **IMPLEMENTED / UNIT-TESTED**, with gaps below | Bounded search, causal replay, online resume, B12 comparison, offline references and metrics. The synthetic six-cell online comparison passed. |
| B01-Q | **IMPLEMENTED / NOT-RUN** | Py-BOBYQA is pinned, and the dependency was unavailable locally. |
| Real Train frame, retained local archive | **REAL-SMOKE-PASS (one frame)** | 4,595 features. Frozen weighted response max error 3.41e−13. LP and QP accepted under the declared 150-iteration QP limit. |
| Complete real trace and cloud deployment | **NOT-RUN / BLOCKED** | No mounted Runpod archive or verified disposable cloud checkout was available. Cloud checkout, Linux resolved dependencies, both mount receipts and representative complete traces remain to be verified. |
| Full-scale experiments | **NOT-RUN** | Stage choices and budgets follow the frozen protocol. |

- [Protocol v1.0](PROTOCOL.md) · [Configuration](source/phase_ii/protocol/config.json) · [Scene and observation manifest](source/phase_ii/protocol/population-public-index.json) · [Matrix generator](source/phase_ii/plan.py)
- [Line A handoff](LINE_A_HANDOFF.md) · [Line B handoff](LINE_B_HANDOFF.md) · [B1 proof and numerical assumptions](B1_MATHEMATICS.md)
- [Synthetic A1 receipt](records/A1_SYNTHETIC.json) · [31-test log](source/UNIT_TESTS.txt) · [real Train frame](records/REAL_FRAME_SMOKE.json) · [70-iteration boundary receipt](records/REAL_FRAME_SMOKE_70_ITERATIONS.json)
- [Resource estimate and authorization proposal](RESOURCE_PLAN.md) · [Deployment and recovery runbook](RUNBOOK.md) · [Deployment manifest](records/DEPLOYMENT_MANIFEST.json) · [Candidate package](RECOVERY.md) · [Package checksum](records/DEPLOYMENT_MANIFEST.json)

Formal selection still needs Train/Validation receipts for M smoothness, C penalties, dynamic descriptor diagnostics, B1 preparation break-even, and the selected B2 combinations. The runnable controllers support bounded jobs. Some jobs recover by replaying an unfinished track or epoch from its last committed boundary. Full substep recovery across the entire formal matrix has not been demonstrated. Only the retained Train frame has a real numerical acceptance receipt. Full-track solver RAM, new runtime estimates and downstream scientific conclusions remain unverified. CARLA dynamic Oracle remains gated on independently verified weight correspondence.

Source provenance was checked against the local records recovered at the earlier closeout. The current session's GitHub direct read failed, so preflight enforces the precise commit and verifies dependency files against its Git objects before executing real workloads. Earlier accepted evidence remains authoritative for the original volume and both mounted namespaces. The new candidate is unpublished, with no claim to a new GitHub commit. [Frozen baseline](https://github.com/Strange-Noah/Camera-LiDAR-backfire/tree/1c8191b73eedd34561733a2536c5ff2b463bbba8) · [Cloud policy](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/1c8191b73eedd34561733a2536c5ff2b463bbba8/docs/CLOUD_ARCHITECTURE.md) · [Cloud handoff](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/1c8191b73eedd34561733a2536c5ff2b463bbba8/docs/ocamo/studies/conditional-audit-optimization-cloud-2026-11-27/CLOUD_HANDOFF.md)

The authorization proposal is one CPU-only pilot, 8 vCPU and 32 GB RAM, the existing EU-RO-1 volume, and a USD 0.50 total ceiling. Confirm the live quote and a provider stop deadline first. The separate full-study envelope is USD 5–15 for planning and must be revised from the pilot receipts. [Pod pricing](https://docs.runpod.io/pods/pricing)
