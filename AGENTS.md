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
