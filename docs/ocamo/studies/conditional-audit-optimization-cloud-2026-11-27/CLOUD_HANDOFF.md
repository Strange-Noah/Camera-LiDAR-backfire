# Camera–LiDAR Backfire cloud handoff

The canonical repository remains this GitHub repository. Use the existing personal branches for baseline and experiment work, following the [cloud architecture policy](../../../CLOUD_ARCHITECTURE.md). Source, configurations and scientific records remain in GitHub. Restricted numerical products and checkpoints remain on the project's original Runpod Standard volume in EU-RO-1, mounted at `/workspace`. The volume was resized in place from 150 to 210 GB. Historical data and reference predictions remained in their existing paths.

## Recovered and verified results

| Asset | Files | Verified bytes |
|---|---:|---:|
| Numerical Oracle archive, mathematical records, nine training runs and Ceiling geometry package | 18,442 | 45,066,652,038 |
| Conditional evaluation and historical evidence, with bytewise duplicate payloads sent once | 1,113 | 2,067,734,279 |

- `/workspace/project-archives/2026-11-27-cloud-migration-v1` contains the primary inventory. Its manifest SHA-256 is `f2d8a0f9412fc37fdd4d908bed45a53265e6c923015844aa31f8e42577a337ad`.
- `/workspace/project-archives/2026-11-27-legacy-evidence-v1` contains supplemental evidence. Its manifest SHA-256 is `5fc9de3b81ab905a810db3cb1208b6ca0e6f612174d2adedd06870fdbdecd3f2`.
- Each cloud root contains `.manifest.json`, `.verified.jsonl` and `.complete.json`. The transfer independently read back the full payloads by SHA-256 and checked archive structure. The individual path and original-to-cloud mapping for private assets stays in the project acceptance record.
- Existing mounted inputs and historical outputs were observed in place. Seven duplicate nuScenes metadata files matched existing cloud SHA-256s and required no upload. Historical datasets and prediction archives were not regenerated or fully rehashed.
- The original transfer CPU was verified stopped after completed readback. Conservative compute spend was at most $0.1841 for transfer and $0.0079 for the preceding metadata and quota checks. Standard capacity increased by $4.20 per month at the published rate. No GPU ran. [Runpod Standard volume pricing](https://docs.runpod.io/storage/network-volumes#pricing)

## Scientific deliverables

- [Conditional Weighting second audit](LINE-A.md)
- [Optimization Foundation and executable smoke](LINE-B.md)
- [Closed 25-condition OCaMo–BEVFusion result](../ocamo-online-spatial-2026-11-17/final-report/SCIENTIFIC_REPORT.md)
- [Spatial 25-condition acceptance](../ocamo-online-spatial-2026-11-17/ACCEPTANCE.json)
- [Ceiling Study completion](../ocamo-ceiling-ii-reference-audit-2026-11-24/completion/REPORT.md)

## Cloud reproduction

Use a disposable cloud checkout on this branch. The mounted CPU runtime is `/workspace/staging/ocamo/venv-cpu/bin/python`. A cloud smoke executed the GitHub-verified foundation with the archived 40-observation trajectory and numerical Oracle row 6. The original Spatial plotting and existing full-method synthetic tests also passed in a temporary local replay of their GitHub-verified trees. The existing BEVFusion overlay still requires its original authenticated environment and checkpoints for full inference and scoring.

```sh
p="/workspace/project-archives/2026-11-27-cloud-migration-v1"
studies=docs/ocamo/studies
/workspace/staging/ocamo/venv-cpu/bin/python -B -m ocamo.optimization.smoke \
  --prepared "$studies/conditional-ocamo-global-gate-2026-11-27/prepared.json" \
  --archive-root "$p/oracle/archive/nuScenes" --oracle-row 6
```

The following paths in a disposable checkout connect the Line A scripts to cloud archive and checkpoint inputs. Use a PyTorch-compatible isolated environment satisfying the frozen training implementation and core NumPy/SciPy dependencies. The diagnostic ran with NumPy 2.3.3, SciPy 1.16.3 and PyTorch 2.13.0. The full 10.10 GB compact cache is derived. The frozen `data.pack` builder reproduced all four saved arrays byte-for-byte on one real 40-frame track, and the complete archive and reconstruction inputs have been preserved.

```sh
oracle="$studies/conditional-ocamo-constraint-oracle-2026-11-26"
training="$studies/conditional-ocamo-training-2026-11-27"
mkdir -p "$oracle/cache"
ln -s "$p/oracle/archive" "$oracle/cache/archive"
ln -s "$p/conditional-training/checkpoints" "$training/runs"
(cd "$studies/conditional-audit-optimization-cloud-2026-11-27" && python -B audit.py && python -B capacity.py)
```

Cloud evidence supersedes earlier local-path references only for verified destinations. Unresolved historical clones and local-only references are preserved privately until their exact dispositions are verified. No local file was deleted as part of the migration.
