# OCaMo operating rules

Follow ancestor project safeguards. The current user-authorized OCaMo policy supersedes historical branch routing: use noah/ocamo-baseline for original unweighted calibration and noah/ocamo-experiments for later authorized extensions. Read docs/ocamo/HANDOFF.md before work. Do not modify historical Rotation branches, main, teammate branches or the closed local preflight branch. Do not create task branches.

Keep large sensor data, CARLA archives and checkpoints remote. No local bulk downloads, paid resource creation/start, large remote downloads or inference without authorization. Preserve the official objective, optimizer, feature extraction and parameters; isolate necessary adaptations. Do not build an alternative estimator before the official example runs. Conditional research requires scope-specific authorization. Never label unexecuted gates successful. Keep private raw logs outside Git and redact public reports.

## Cloud-only architecture

Follow [the branch's cloud architecture](docs/CLOUD_ARCHITECTURE.md). Use GitHub for source and scientific records, and authorized Cloudflare R2 storage for large data, models and outputs. Run normal development, validation and experiments in the cloud. Keep only selected final deliverables and human-authored materials on the Mac. Use verified reversible quarantine moves for local cleanup. Continue to honor scientific, permissions and spending boundaries.

## Mandatory Research Delivery

A formal research task reaches `COMPLETE` only after all seven requirements pass.

1. **Research Execution.** Execute the frozen tasks and required statistics.
2. **Scientific Acceptance.** Verify population, experiment matrix, source and input identities, metrics and result coverage. Preserve negative results, failures and unresolved bounds.
3. **R2 Archival.** Persist raw artifacts, execution state, outputs and receipts. Update the authoritative asset registry with R2 object identity, version, size, content SHA-256, access conditions and recovery instructions.
4. **GitHub Delivery.** Commit complete reports, reviewable statistics, figures, protocols, reproducible code and environment specifications, and the R2 raw-asset index to the existing research branch.
5. **Independent Readback.** Read R2 and the exact remote GitHub commit independently. Verify content hashes, version identities, reviewable links and recovery. Record public derivations and pseudonymization explicitly.
6. **Resource Closure.** Confirm provider termination, remove task-scoped temporary authorizations and expendable execution assets when authorized, stop related schedules and account for residual billing. Record any independently inaccessible invoice.
7. **Final Handoff.** Provide the scientific findings, pinned GitHub links, the authoritative R2 entry, acceptance evidence and remaining limitations.

Use `SCIENCE_ACCEPTED / DELIVERY_PENDING` while publication or independent readback is pending. Use `DELIVERY_BLOCKED` when a required delivery or verification step faces a real access or technical block. Completion requires independently verified R2 and GitHub delivery and closed compute.

### Default Authorization

The owner grants standing authorization within the established OCaMo project for R2 research archival, GitHub research delivery, project navigation and documentation maintenance, and ordinary commits and fast-forward pushes to the existing designated research branch. Routine deliveries require no new approval. This authorization preserves dataset licensing, privacy, repository visibility, access and spending boundaries. New paid compute, permission changes, protected-branch merges, history rewrites, force pushes and deletion of historical assets require separate explicit authorization. The default branch and teammate branches stay protected.

### R2-First & GitHub-Complete

R2 is authoritative for complete research assets and recoverable execution state. GitHub is authoritative for versioned research methods, reproducible source and environment, complete public research reports, reviewable results and navigation. Keep reciprocal versioned references and independent acceptance evidence. Restrict sensitive and licensed inputs to their approved R2 scope and publish their authorized object references and hashes. Use the [cross-phase research index](docs/ocamo/RESEARCH_INDEX.md) as the review entry point.

## One-shot Deployment & Unsupervised Execution

Formal OCaMo research uses one deployment of a frozen protocol and a deterministic task graph. Define task identities, dependencies, applicable experimental coordinates, input hashes, outputs, resource bounds, acceptance evidence and recoverable failure handling before large-scale execution.

- **AI** owns research design, implementation, scientific decisions and final interpretation.
- **Controller** owns task selection, deterministic batching, independent readback, recovery, resource admission, authorization cleanup and resource release. It preserves task-level state in R2 and distinguishes provider exit, artifact acceptance and scientific acceptance.
- **Worker** executes approved frozen tasks and persists results and checkpoints at task boundaries.

Reuse existing tools and keep implementations within approved scope. Size batches using measured throughput, storage, memory, platform limits and authorization expiry. Keep online timing isolated. Use deterministic priority, mutually exclusive task claims, bounded retries and backoff. Preserve accepted work and hold Historical Test and its inputs until the complete pretest freeze passes independent verification.

Before unattended formal execution, verify a real cross-session handoff. The controller independently confirms the first session's terminal state, reads back outputs, removes its temporary authorization and starts a disjoint second session. Verify restart recovery, duplicate prevention and shutdown. Record the controlling environment and its availability requirements explicitly. Workers must remain independent of the controlling device once submitted. Report any remaining dependency of the control plane separately.

Avoid manual or AI batch replenishment as routine operation. Scientific exceptions, integrity failure, true access or resource blockers and final attribution may require intervention. Use a verified completion event for final delivery when available, or one final delivery check. Apply Mandatory Research Delivery and all existing permission, budget, credential and cleanup rules.
