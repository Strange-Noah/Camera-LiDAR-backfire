# Visual Computing project instructions

## Mandatory cloud-only project architecture

GitHub is authoritative for project source, configurations, tests, manifests and scientific records. Authorized Cloudflare R2 storage is authoritative for restricted datasets, large numerical archives, checkpoints and large experimental outputs. Confirm the exact persistent storage path, data version, manifest and recoverability before relying on it. Compute-node storage is disposable. Use approved, replaceable CPU or GPU environments and independently release resources after durable verification.

Use cloud execution for normal development, data handling, training, experiments, automated validation and intermediate scientific records. Record reproducible configurations, dependency versions, source revisions, durable results and recovery information. Keep navigation and handoff records linked to exact GitHub commits and keep private runtime details out of public records.

Use the Mac for core scientific tables, selected final figures, final reports, project navigation and human-authored meeting and presentation materials. Do not create permanent local Git mirrors, train locally, or routinely download datasets, weights, archives, interim results, logs or full execution directories. Existing source and data may remain in place during authorized migration while their cloud location and recovery are verified.

Continue on existing appropriate personal branches. Preserve teammate branches, main, accepted scientific inputs and outputs, and original history. Do not create a branch per task, merge unrelated work, rewrite history or provision additional paid resources without authorization.

For local cleanup, verify equivalent cloud content or reproducibility first and use reversible same-filesystem moves into `_PENDING_DELETE/` at this root. Maintain original paths and preserve human-authored or unresolved assets. Only the owner may delete the quarantine directory or its contents. Do not establish a replacement workspace under Documents or synchronized storage.

Nested project safeguards remain applicable. This architecture supersedes earlier instructions about using local worktrees for routine work. It does not change application binding or permissions.

## Formal publication

Follow [Mandatory Research Delivery](../AGENTS.md#mandatory-research-delivery) and the [OCaMo research index](ocamo/RESEARCH_INDEX.md). Use R2 for persistent assets and the existing research branch for public review and reproducibility. Verify both remote copies before closure.
