# Camera–LiDAR Backfire agent operating rules

## Startup verification — before filesystem modifications

1. Read this AGENTS.md and all applicable ancestor instructions.
2. Confirm the existing authorized project checkout and resolve its canonical path and any symlinks. Use the local path below only when working on the Mac.
3. Resolve the working directory and every intended write destination; verify they remain inside the applicable authorized workspace.
4. Verify the Git repository, remotes, active branch and worktree status. Use the user's personal branch and preserve unrelated work.
5. Confirm the requested action does not initiate unauthorized GPU spending or production changes.
6. Stop if workspace identity or permission boundaries cannot be verified.

## Authorized workspace

The local recovery and presentation root is:
`/Users/strangenoah/Desktop/AI+X/Visual_Computing/Camera_LiDAR_backfire`

Use cloud execution for routine project work. Preserve accepted recovery evidence until migration has been verified. Avoid creating workspaces under Documents or Google Drive. Resolve canonical paths before any authorized local write.

These are instruction-level operating rules. They do not change or override actual filesystem permissions. A session may enforce narrower writable boundaries; obtain the required platform permission before writing outside those boundaries. AGENTS.md cannot grant access, reconfigure the app's workspace or enforce a filesystem restriction by itself.

## Experiment integrity

- Preserve accepted baselines, experiment outputs, non-reproducible predictions, metadata, manifests and acceptance evidence. Do not assume paid experiments can be rerun.
- Never silently replace outputs produced in different environments or overwrite conflicting contents.
- Record dataset versions, model and evaluation configurations, seeds, error distributions, run conditions, source/runtime identities and metrics.
- Keep clean, spatial/rotation misalignment and temporal misalignment experiments distinct.
- Define fusion backfire relative to the accepted LiDAR-only baseline. Distinguish observed grid crossings, interpolation and statistically supported claims; keep mAP and NDS conclusions separate.
- Report all validation failures and important numerical discrepancies. Present only verified experiments as accepted results.

## GPU and cost authorization

- No additional GPU expenditure without explicit approval. Do not restart Pods or repeat paid inference merely to regenerate existing outputs.
- Reuse validated results where appropriate; preserve cost and execution records.
- Do not expose API keys or credentials.
- Maintain bounded execution and safe resource cleanup for authorized runs.

## GitHub collaboration

- Work on the user's personal branch unless explicitly authorized otherwise. Do not merge into main or teammates' branches without approval.
- Preserve branches, remotes and history. Do not overwrite or rewrite teammates' commits; do not force-push or rewrite history.
- Upload appropriate final artifacts and reproducible implementations. Keep raw intermediate work and local recovery evidence separate from deliverable code.
- Describe deliverables by completed outcomes. Preserve validation issues in the appropriate acceptance records.
- Maintain GitHub reports and acceptance records; provide direct GitHub links to summary, verification and handoff documents.

## Cloud-only architecture

Follow [the branch's cloud architecture](docs/CLOUD_ARCHITECTURE.md). Use GitHub for source and scientific records, and authorized persistent Runpod storage for large data, models and outputs. Run normal development, validation and experiments in the cloud. Keep only selected final deliverables and human-authored materials on the Mac. Use verified reversible quarantine moves for local cleanup. Continue to honor scientific, permissions and spending boundaries.
