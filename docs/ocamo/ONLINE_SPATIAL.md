# Six-camera per-frame OCaMo → BEVFusion integration

Status: NOT GPU-READY. Read online_spatial/FORMAL_READINESS.md for the current
2026-11-17 boundary. CPU component ran previously; no GPU was created. No
detection recovery or end-to-end inference pass is claimed. Historical sections
below preserve prior decisions; the newest readiness record is authoritative.

Branch noah/ocamo-experiments was intentionally fast-forwarded from95c3fa4 to
verified38764c3 before isolated new code. Frozen baseline branch unchanged.

## Implemented and checked

- online_spatial/integration.py: six independent frozen PaperTracker instances,
  scene reset, chronology checking, unchanged Gaussian/dynamic-support objective,
  Preselection Off, post-update frame-specific states with full optimizer state,
  unchanged translation, initial/residual errors and camera-specific visibility.
- Exact original manifest loader checks recorded file SHA256 and condition ID;
  uses saved Q directly, never calls a rotation RNG.
- Dataset adapter applies one token's six states before the original transform
  pipeline; original injector handles zero correction with exact byte identity.
- generate.py: shared LiDAR corner extraction, camera-specific existing Canny/crop,
  intrinsics and acquisition-time sensor2lidar from frozen infos. Missing physical
  files stop execution. Existing invalid-feature checks carry latest correction,
  preserve detection tokens, and record status. State resets at every scene.
- Causal trajectories can be precomputed on CPU then consumed by original token
  order on GPU; each token state uses only past/current observations. Entire
  original6019 population is retained, including39–41-frame scenes.
- Per-scene gzip checkpoints, hashes, original identities and explicit output
  byte budget allow completed scene/conditions to resume without rerunning.
- One focused synthetic geometry/state check passed: zero correction byte identity,
  exact inverse only as test oracle, six independent camera compositions,
  intermediate rotations, unchanged translations and scene reset. Real prediction
  zero-correction tolerance and six-view sensor processing remain NOT EXECUTED.

[Geometry evidence](online_spatial/geometry-check.json).
[Prepared25-condition pairing manifest](online_spatial/paired-plan.json).
Corrected prediction fields are intentionally null, not fabricated results.

## Remaining execution wiring

GPU runner/compact prediction receipts are now prepared (see latest section); connect to the frozen original
BEVFusion runtime, and use the accepted formatter/devkit evaluator. Do not treat
this core adapter as a completed detector integration. Early/late evaluation must
filter predictions AND standard GT to exactly matching tokens; report token and
GT counts. Scene/time/camera calibration summaries and five figures require actual
execution. No dataset-level metric may be assigned to a scene.

Local original manifest admission folder has23 saved conditions; sigma2_seed0
and sigma2_seed2 originals need restoration from existing records/volume. Their
expected condition/file hashes exist in the paired plan. Never substitute the
64-frame throughput fixture or regenerate a merely same-seed rotation.

## Resource estimate, not authorization

Current original CPU h369s5s77xhlqi is EXITED,2vCPU/4GB,$0.06/hour. Other attached
CPU is EXITED too. No GPU exists on the account. Existing volume150GB; last
measured free quota7.347GB, not a fresh measurement.

Live catalog via /v2/catalog/gpus returned RTX4090 24GB, secure$0.89/hour,
EU-RO-1 availability LOW, min31GB RAM/12vCPU. Capacity must be reread before
creation. The earlier /gpu-types route404 was resolved by reading live OpenAPI.
No resource has been started/created; no storage upgrade is authorized.

Existing verified RTX4090 qualification measured64 fresh frames in11.5169s
loop (5.557fps); steady inter-forward6.162fps excludes cold interval. Original
full-run records measured6019/3286.15–3331.64s (1.81–1.83fps). For150,475 NEW
corrected forwards, inference-loop projection is about7.5–23.1GPU hours; plan
8–24GPU hours plus setup/evaluation overhead, or$7.12–$21.36 compute at current
secure quote. This is an estimate, not a bill cap or a claim of full-run optimized
throughput. Reference Clean/Perturbed/LiDAR inference is not rerun.

Full calibration has902,850 camera observations. Six-view CPU throughput is not
yet measured. Scaling the prior431s entire threshold-session upper (6720 observation
updates INCLUDING setup/plots/transfers) gives a deliberately loose~16.1h proxy,
~$0.97 at existing CPU rate, before official scoring. This is NOT measured full-grid
runtime. A bounded30min/$0.03 original-CPU session can restore tiny manifests,
verify existing six-view files/runtime/storage and execute the actual calibration
component on the fixed first two complete scenes, then stop. No data downloads,
training, GPU or new storage are proposed for that session.

Compact prediction storage: if <=500 detections/sample and9 float32 box values,
float32 score,int16 label, raw arrays are bounded around3.16GB for25 conditions;
compression may reduce this. This must be checked against actual original output
schema, not silently enforce truncation. Plan <=1GB causal logs plus one <=1.5GB
formatter scratch condition and >=1GB safety. With7.35GB historical free this is
tight; fresh quota and original archive locations are mandatory before full run.
No duplication of25 full JSON prediction outputs. Never delete original data or
results or resize storage automatically.

## Calibration command after explicit CPU authorization

```sh
python -m ocamo.online_spatial.generate \
  --pairs docs/ocamo/online_spatial/paired-plan.json \
  --manifest-dir /path/to/original/hash-verified-manifests \
  --infos /workspace/datasets/nuscenes-validation/nuscenes_infos_val.pkl \
  --infos-sha256 ORIGINAL_ACCEPTED_INFOS_SHA256 \
  --output /workspace/results/ocamo-online-spatial/calibration \
  --output-budget-bytes 1073741824 --condition sigma1_seed0 --scene-limit 2
```

Per the2026-11-17 instruction, full CPU preprocessing may omit the last two
selection options after its own bounded CPU authorization, before GPU acquisition.
Full detector inference still requires the zero gate and formal execution grant. Full corrected predictions,
metrics/figures remain pending. GitHub read-only; new work unpublished.

## Verified CPU component and current execution boundary

The authorized original CPU session completed and was GET-confirmed EXITED.
Actual existing volume used142,666,713,600 bytes; conservative free7,333,286,400B.
Fusion weights and original runtime cache exist. All25 original manifests now
pass exact original file hashes AND canonical condition identities. Missing
sigma2_seed0 was restored from its existing full6019-frame local original
SHA2565f45e23e9674c04c3f4fd7be7a94f7ba6f7348dd1d66975d9f9017ddab289c81,
into a new admission directory; original files remain unchanged. No RNG was used.
Remote admitted folder:
/workspace/results/ocamo/2026-11-16-online-spatial/admitted-manifests.

The actual first two chronological complete scenes at original sigma1_seed0
(39+40 observations) completed on CPU:79 samples,474 camera observations,
12 scene-camera trajectories;120 burn-in observations and354 valid updates,
zero zero-update trajectories.10 trajectories improved and2 worsened. These are
ONLY calibration-component results, not BEVFusion recovery results.
[CPU summary](online_spatial/cpu-component/summary.json), full per-frame states
and receipts are under online_spatial/cpu-component/trajectories/.

The initial adapter attempted cam_intrinsic; the accepted infos use
camera_intrinsics. That schema error was recorded and corrected without changing
feature extraction or optimizer, then the same fixed two scenes completed.
Actual CPU source snapshot is retained under cpu-component/source/; subsequent
GPU trace-callback additions are separate and do not change the tracker.
CPU estimated upper$0.00887 excluding existing storage; no GPU started.

## Detector/evaluation entrypoints prepared, still unexecuted

infer.py uses the ORIGINAL qualified runtime/throughput overlay, frozen checkpoint,
config/source/input/runtime identities, four ordered workers, original per-token
LiDAR RNG and forward RNG restoration. It inserts causal token-indexed calibration
before existing data transforms. Compact predictions are uniquely keyed by original
condition plus calibration chunk identities and adapter source; per-token hashes
permit resume. A required cumulative output budget fails rather than resizing.
Zero-correction execution uses the same pipeline with theta=0 for the strict gate.

Example within the original non-root readonly workload wrapper and prepared
BEVFusion runtime (not the lightweight OCaMo CPU venv):

```sh
python -m ocamo.online_spatial.infer \
  --pairs docs/ocamo/online_spatial/paired-plan.json \
  --manifest /workspace/results/ocamo/2026-11-16-online-spatial/admitted-manifests/sigma1-seed0.json \
  --config ORIGINAL_HASH_MATCHING_RESOLVED_CONFIG.py \
  --checkpoint /workspace/checkpoints/bevfusion/bevfusion-det.pth \
  --calibration /workspace/results/ocamo/2026-11-16-online-spatial/cpu-component \
  --expected-inputs /workspace/results/validation-baseline-preparation/validation-full-preflight-fusion/input-selection.jsonl \
  --condition sigma1_seed0 --execution-id CURRENT_OWNED_POD_ID --output /home/bfbaseline/results/online-spatial/predictions \
  --output-budget-bytes 3758096384 --execute-gpu
```

Run the zero-correction check in a separate identity namespace by adding
--zero-correction. `evaluate.py --zero-reference ORIGINAL_PERTURBED_HANDOFF`
uses unchanged validate_zero_predictions (atol1e-4,rtol1e-5; exact labels).
No relaxed tolerance is introduced. A failure blocks the full grid.
Original sigma1_seed0 prediction handoff was subsequently recovered and hash-verified
from the accepted archive; see current execution status below. No reference
inference was rerun.

`evaluate.py` reconstructs original raw box types from compact arrays and calls
existing format_subset. Full6019 uses standard NuScenesEval; requested subsets
use existing official_subset with pinned devkit1.1.9 and matching filtered GT.
Subset sample and GT counts are recorded. Formatted JSON is only new scratch and
is removed after successful metric receipt; compact predictions remain preserved.

```sh
python -m ocamo.online_spatial.evaluate \
  --predictions /path/to/new/recovery-identity \
  --infos /workspace/datasets/nuscenes-validation/nuscenes_infos_val.pkl \
  --dataroot /workspace/datasets/nuscenes-validation --output /path/to/new/evaluation
```

For zero checks add --zero-reference; for early/late add --subset-tokens.
Predeclare early as each scene's first10 chronological samples (1500 across full
population), late as the remaining4519. No synthetic padding/truncation. These
subsets are identical for corrected and cached original predictions.

These GPU/evaluation entrypoints have syntax checks only; their real runtime and
prediction gates are NOT VERIFIED yet. Full CPU grid, corrected GPU predictions,
official metrics, five figures and final recovery conclusions remain pending.


## Current execution status — 2026-11-16

**BLOCKED BY REGIONAL GPU STOCK; no detector/scoring PASS is claimed.**
Read-only live catalog on the latest continuation lists no RTX4090 in EU-RO-1.
Both existing CPUs h369s5s77xhlqi and fc6ypwq4yajvmj are GET-confirmed EXITED.
No new GPU allocation request was submitted; no GPU exists to delete. Original
volume p6vb29fmlu and accepted outputs are intact. Do not switch regions, migrate
storage or substitute incompatible Blackwell hardware under the existing grant.

User authorized only sigma1_seed0 / the two completed calibration scenes:
existing 16GB CPU up to45min/$0.15 plus one EU-RO-1 Secure RTX4090 up to1h/$1.00,
combined$1.15 excluding existing storage. Full25 grid is NOT authorized.
The 16GB CPU container never became ready; it was stopped without running a
workload. This session upper runtime514.365s at$0.16/h (~$0.02286).
Original2vCPU was used under its separate prior30min/$0.03 grant to recover
reference predictions: cumulative1391.616s at$0.06/h (~$0.02319), stopped. These
are elapsed-time cost estimates, not invoiced billing. No resource is running.

Accepted sigma1_seed0 archive452d2464ffb214f41dcb1a7f837501e535141e165b80043820762288c8808f2f
was read and verified in place; seven handoff members retained in the new
/workspace/results/ocamo/2026-11-16-online-spatial/e2e/original-reference.
Four verified shards total252,950,226B; extracted required members138,584,408B.
Raw prediction SHA2565c775881c6008a82d13044d39ffbaf831ab1473de2a6e135b8f31e068e2267e4.
No scientific source archive, existing sensor files or predictions were changed.

GPU pilot supervisor is prepared privately. It first runs79 zero-correction
predictions, strict frozen comparison and exact cached-reference subset scoring;
only a PASS permits79 corrected predictions and matching subset scoring. CPU
scoring may use CUDA-masked CPU processes on this same authorized GPU machine,
within its one-hour cap, instead of restarting the unhealthy existing CPU.
Scientific workloads use the original non-root readonly wrapper. A root publisher
copies only new pilot outputs to persistent storage; an independent bounded guard
stops and deletes only the newly created GPU, retaining the original network volume.

**Resume detail:** the already-staged remote runtime-overlay.tar predates the
latest inference/evaluation/publisher fixes. After bootstrap, apply the prepared
private e2e/pending-code-update.json via Pod exec and compare returned hashes to
pending-code-sha256.json BEFORE running /opt/management/run_gpu_pilot.py. Do not
execute the stale overlay alone. CPU-component source snapshots and frozen receipts
are preserved. GPU trace-only adapter additions do not rewrite CPU provenance.
For a future full CPU grid use a new versioned output namespace with its current
source digest rather than overwriting the two-scene receipts.

analyze.py prepares all five requested figures and numerical tables, but refuses
an incomplete grid. It has syntax verification only; it has NOT produced figures
or results. No placeholder curves were created. Full CPU grid, GPU equivalence,
corrected predictions, official metrics and scientific conclusions remain pending.
All new work is local/unpublished. Published baseline remains
https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/85f489a840a65bacbbe139b9781fc062faac58e0/docs/ocamo/FULL_METHOD_RESULTS.md.


## Formal execution readiness —2026-11-17

See [component readiness](online_spatial/FORMAL_READINESS.md). Read-only durable
30s inventory monitoring is active for24h; acquisition is disabled. Full CPU
trajectories, live storage proof, GPU zero gate and formal end-to-end controller
acceptance remain pending. Formal grant proposal is separate from the existing
$1.15 two-scene grant; no full-grid spending is inferred. Source/configuration
entrypoints are prepared, not represented as runtime PASS.


## Current CPU/B64 readiness —2026-11-17

FORMAL_READINESS.md now records the authorized running full CPU preparation and
B64 restoration. Earlier “CPU unauthorized” and synchronous-writer descriptions
are historical. Actual full CPU admission is pending; GPU budget is still pending.
Use live full-cpu/CPU_STATUS.md under recovered reports for completion/shutdown.
New current GPU source/bridge is staged locally with hashes, not executed. Original
B64 performance passed while numerical identity failed; new GPU gates are mandatory.


## CPU complete —2026-11-17

Latest FORMAL_READINESS.md supersedes earlier running/preprocessing-incomplete
notes: all3750 chunks /150475 states /902850 camera observations admitted PASS;
CPU stopped and account-confirmed EXITED; metadata retrieved. Complete trajectory
files remain on the original volume. GPU$27 formal approval and real GPU gates
remain pending. No corrected detector metrics or figures have been generated.
