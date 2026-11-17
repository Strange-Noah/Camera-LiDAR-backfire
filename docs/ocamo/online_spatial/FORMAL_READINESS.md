# OCaMo–BEVFusion readiness — CPU accepted,2026-11-17

**All CPU preprocessing is complete and accepted. No GPU has been created.**
Latest runtime source checkpoint4b7af32; CPU execution used its separately frozen
source package2c0bff459bce, not an edited live working copy. New work is local only.

| Requested answer | Current verified answer |
|---|---|
| Is all CPU-side preparation complete? | **PASS.**25 original conditions ×150 scenes;3750 committed chunks;150475 sample-condition states;902850 camera observations /22500 scene-camera trajectories. Every condition has exactly6019 original samples and passed admission. |
| Was previous parallel B64 already active? | **Partially at7c13de3.** Four ordered CPU workers, prefetch2, batch1, workers before CUDA, RNG restoration and saved token-specific calibration were active. |
| Have missing optimizations been integrated? | **Source/CPU tests PASS.** Original bounded B64 writer queue/snapshot/drain reused with compact NPZ commit; depth2 asynchronous compression/writing restored. Verified cached predictions skip sensor preprocessing and inference. Per-token six-camera tensor/trace checks added. Actual GPU throughput/equivalence remain unverified. |
| What depends on obtaining GPU? | Actual frozen CUDA/model/ops execution; zero replay against original Spatial reference; actual corrected six-view inference; prediction persistence/readback; measured performance/memory; pilot-based full-grid storage admission; first10minutes of formal inference;25-condition detection/scoring/figures. |
| Is formal unattended execution accepted? | **Not yet.** Bridge, detached job, result retrieval and independent budget guard are prepared/disarmed. Explicit formal GPU approval and actual GPU gates/supervision remain required. |

## Completed CPU evidence

CPU h369s5s77xhlqi was resumed only under explicit24h/$1.44 authorization,
using its recorded$0.06/h rate. It completed preprocessing and admission, metadata
was retrieved, and the detached guard stopped it and GET-confirmed **EXITED**.
Upper wall duration 7517.15s (~2h5m); compute estimate
**$0.125286**, not a posted invoice; existing storage excluded.
Full admission checks validate hashes/provenance, original condition/Q identity,
all6019 tokens per condition, scene boundaries, chronological per-camera states
and coverage. No missing-sample waiver or synthetic padding was used.

Complete trajectories: **343,092,799 compressed bytes** on the existing volume:
`/workspace/results/ocamo/2026-11-17-online-spatial-formal/calibration/`.
They remain remote; no sensor datasets/checkpoints or bulk trajectory copy was
downloaded to the Mac. Local final metadata and acceptance are at recovered-root:
- `reports/ocamo-online-spatial-2026-11-17/full-cpu/final-artifacts.json`
- `reports/ocamo-online-spatial-2026-11-17/full-cpu/ACCEPTANCE.json`
- `reports/ocamo-online-spatial-2026-11-17/full-cpu/cleanup.json`

Final complete.json and admission PASS are authoritative; progress.json retains
the last RUNNING write event and must not override those final receipts.
Frozen CPU provenance: core16e9b2f75ec883b3d597229d9209bbcc8d1ad6d831a22d94b6b7e77eea56524b;
adapter35ad4254df160379ceb5f3315d140074522f960799cc83bfc2c8376dfb1378f9;
generator0c20ad6bf0238e6d41d84d18beb52002f2037b9dd2e45c3279e479518de29223;
infosb58c90ad6b8067df115be7d97b397f7c81d4a6aac2ed887384928ae88dce464c.

Physical checks also passed:42133 OCaMo keyframe paths;53215 detector LiDAR paths
including the frozen selected sweeps; zero missing/unreadable. All25 original
prediction archive indexes/receipt hashes/shard sizes accessible, without repeating
all historical payload audits. Actual reference decoding verifies payloads when used.
Existing weights/runtime cache are present; actual GPU runtime acceptance remains live.

## Historical B64 and new path

Verified recovered timing: A64 **56.5056508010s**, B64 **28.9297879210s**,
**1.9531996209×**. Throughput threshold1.5× passed, but unchanged strict prediction
identity **FAIL_UNCHANGED: boxes_3d differ**; overall **INCONCLUSIVE**. This is not
OCaMo throughput, numerical-equivalence qualification or a reason to relax the gate.
Primary historical report remains project-root
`reports/rotation-proven-execution-001/recovered-results.md`.

Reused original pipeline.py and OrderedWriter source hashes match preserved copies.
Already active: four-worker/prefetch2 CPU/GPU preparation overlap; one-time manifest
validation; per-condition calibration dictionary inherited by workers; shared CPU
LiDAR/camera features across25 conditions. Restored: bounded asynchronous writes.
Adapted: compact storage, hashed geometry binding, validated-cache preprocessing
skip, execution-id receipts and allocation-isolated pilot logs. Model precision,
MMDataParallel, batch size, upstream transforms, Q matrices and optimizer unchanged.
CPU tests passed sync/async array identity, six-view snapshots, commit/drain order,
geometry readback, cache replay/foreign rejection and failure propagation. GPU
acceptance still uses the intended original Spatial predictions, not the old A64
benchmark as a substitute. No extra A/B rerun or post-hoc tolerance was introduced.

## Storage and acquisition boundary

Fresh **post-calibration conservative free space:6,755,383,808B (~6.76GB)** on
original150GB volume p6vb29fmlu,EU-RO-1. CPU preparation/storage are accepted.
Full prediction storage remains conditional:500 boxes/sample imply3.160GB raw
arrays before compression; filesystem allocation, receipts, geometry/input logs
can materially increase retention. The pilot must measure allocation on the
**persistent filesystem**, not assume POSIX home uses the same allocation units.
The bridge applies20% projection margin plus512MiB overhead, refreshes actual
quota use, reserves1GiB, and checks temporary space before full inference.
No resize, purchase, clipping or deletion of old outputs is authorized.

Prepared execution sequence:
`approved GPU + CPU PASS → prearmed ownership/budget guard → pinned cached bootstrap
→ streamed current-source hash readback → zero/corrected79-frame pilot
→ actual persistent-storage admission → detached25-condition inference
→ standard evaluation/five figures/results → durable verification → deletion/GET404`.
First10-minute supervision starts at actual inference and requires recent committed
outputs, readback SHA, utilization/VRAM/memory/disk evidence and live guard heartbeat.
Completed verified conditions are skipped on resume; conflicting artifacts preserved.
Selected final reports/figures/manifests are retrieved automatically before GPU
release; raw prediction arrays remain on the original volume. These live GPU
lifecycle steps are prepared, not claimed executed by mocked local tests.

GPU formal budget **up to$27 remains unapproved**; only the CPU portion$1.44 was
approved. New automatic acquisition is not running. Existing read-only inventory
remains30s through2026-11-18 00:15:22 Asia/Shanghai. CPU progress checks were reduced
to5min per user request. Local guards have temporary idle-sleep prevention; the
control Mac must stay powered/networked. No server-side/power-loss guarantee.
An optional container-internal credential API probe was rejected by automatic
approval review because that credential source lacked explicit authorization;
it did not execute. The accepted standard local account connection performed
CPU cleanup; no alternate container-credential access followed the rejection.

Published [B64 writer](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/5e8bf5701ad4db1da13d73eabd361eb10668a10e/rotation_robustness/pipeline/analysis/throughput/writer.py)
and [OCaMo baseline](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/85f489a840a65bacbbe139b9781fc062faac58e0/docs/ocamo/FULL_METHOD_RESULTS.md).
All new evidence/results/code remain **local/unpublished**; GitHub read-only.


## Authorized GPU acquisition and initial startup failure —2026-11-17

The user approved cumulative30h/$27 and an initial~$10 balance. Account cash
was read as$9.5300; reserve$2 with a$2.10 graceful-pause trigger. Top-ups never
reset the authorization. First owned RTX4090 o4py5hsfr6srkh ($0.89/h, EU-RO-1,
original volume) bootstrapped and launched the detached pilot, but failed before
any formal prediction. The independent guard preserved the volume and confirmed
Pod deletion by GET404. Estimated GPU compute upper bound$0.038812 (156.99s),
not an invoice. This is NOT a passed two-scene check or production measurement.

Concrete remote exception detail remains on persistent chain/pilot logs. The
next authorized allocation first retrieves those logs and waits for a targeted
repair before launching inference. Cumulative spend ledger carries the initial
attempt forward. Error-log retrieval has been added to automatic cleanup;
staged JSON newline handling was corrected independently. No scientific method,
reference predictions, numerical gate or frozen OCaMo configuration changed.
GitHub remains read-only.


## Authoritative GPU outcome —2026-11-17

Formal production is BLOCKED, not running. The79-frame/two-scene zero-correction
replay completed but the unchanged original validator failed boxes_3d. Do not
waive tolerances, infer historical B64 prediction identity, rerun automatically,
or launch25conditions. Concrete logs and FAIL evidence recovered locally in
reports/ocamo-online-spatial-2026-11-17/GPU_EXECUTION_REPORT.md (relative to the
recovered rotation working copy), plus its acquisition evidence. Both owned GPUs
o4py5hsfr6srkh and14qby9icvgnitt independently GET404; original150GB/EU-RO-1
volume preserved. GPU compute upper estimate$0.104715, not invoice. Current cash
API$9.477370, may lag. No10min production measurements or valid ETA; top-up
recommendation$0 pending pairing repair. Acquisition disabled/root STOP; original
read-only inventory continues to its deadline. Original $27 cumulative cap and
$2 balance reserve remain recorded. No GitHub changes or scientific output
overwrite. Completed CPU trajectories remain accepted. Shortened bound deadline
one second fixes floating-point cost-boundary arming, with offline check PASS.


## Saved zero-replay quantitative decision —2026-11-17

Latest focused comparison supersedes the unknown-magnitude GPU failure note.
All79 saved frames analyzed, no inference rerun. Geometry/sample PASS:474 camera
states,1422 effective matrices exactly equal to frozen original,79 tokens at
original positions0..78, GT hashes/camera order/zero theta/Q all unchanged.
Strict identity remains FAIL(78/79 frames).15,798 predictions per side;15,718
matched(99.494%);80 unmatched each;2859 assigned pairs reordered.19 frames change
all-score class histogram;3 frames cross diagnostic score0.1,1330→1331 retained.
Matched retained XY median1.313mm/P9510.788mm; confidence P950.003662 vs historical
0.005127. Typical differences broadly comparable, but retained non-cone yaw
P950.895°/max22.185° vs historical0.422°/3.693°. One retained bus per arm unmatched;
nearest candidate yaw42.048° despite5.769mm center proximity. History covers
only22/64 nonrandom sigma2 frames, not a statistical variability bound.
Separate quantitative decision FAIL for blanket harmless-path acceptance; no
wrong geometry found, no causal B64 defect or mAP impact asserted.

Private exact report under recovered root:
reports/ocamo-online-spatial-2026-11-17/zero-quantitative/REPORT.md, plus CSV/JSON
arrays, matching records, receipt/hash provenance and acceptance.json.
Authorized CPU15min/$0.015 stopped/GET EXITED after313.01s; compute upper$0.005217
(not invoice). No GPU or training; original data/results unchanged; GitHub read-only.

Next formal protocol must use same B64 entrypoint/config/model/input/Q/sample/seed
for BOTH zero and corrected predictions, primary paired metrics against B64zero.
Original Spatial remains separate historical reference, not interchangeable
denominator. Current production.py still uses original accepted metrics and old
cross-path gate: adapt that pairing and resource/storage estimate before declaring
readiness. No new broad study, threshold tuning or automatic GPU acquisition.
Existing cumulative$27 authorization is preserved; user's latest instruction
requires authorized future execution of the revised plan.


## User decision: corrected-only formal execution —2026-11-17

This section supersedes the earlier requirement to produce B64zero references
and closes Zero-replay diagnosis. User explicitly accepts proceeding with the
quantified inference-path limitation, not a numerical gate PASS. Keep strict
identity FAIL and prior quantitative decision unchanged. Execute only B64OCaMo
Corrected25×6019, frozenCPU25×150 calibration, historical Spatial/Clean/LiDAR
references. No new Zero inference, CARLA, training or unrelated ablations.

Controller now requires corrected-only-decision.json plus explicit bound grant;
removed Zero-pilot gate/invocation under this decision. Scientific inference,
optimizer and model are unchanged. First79+ durable **production** samples drive
actual persistent-allocation projection with20% margin+512MiB extra;1GiB free
floor and prediction/output budgets still enforced. No separate pilot workload.
First10min actual inference measured before unattended admission; receipt/hash
readback and measured storage admission required. On budget/reserve/failure or
completion, persist then delete only ownedGPU, retain originalvolume.

Current verified balance$9.392286; reserve$2, trigger$2.10. PriorGPU estimate
$0.104715 is carried forward; cumulative max$27 incl container reserve, remaining
GPUcompute$26.595285 after$0.30 disk reserve. Max<=.89/hourSecureEU-RO-1 compatible
24GB+; original network volume only. Existing30s inventory remains to original
deadline. Cumulative runtime not reset. Funding top-ups never raise authorization.

Reports must state currentB64 vs historical inference-path limitation and caution
against attributing small mAP/NDS changes solely to OCaMo. Acquisition and live
measurements are recorded privately under recoveredroot/reports/
ocamo-online-spatial-2026-11-17/acquisition. GPU live success not yet claimed here.
GitHub read-only; all previous evidence/results retained.


## Production storage adjustment —2026-11-17

First corrected production allocation q88burnwtd3cq1 committed156 frames, then
physical-volume projection failed:11.6367GB projected vs5.6704GB output budget
(6.7441GB free). Guard saved results and deletedGPU, GET404. This is a capacity
failure, not a new Zero or calibration investigation. No complete metric yet.

Resume preserves all156 original loose files and their scientific source hashes.
Only durable transport now packs committed NPZ/receipts into immutable<=128-token
tar shards, with archive/file hashes and an immutable geometry prefix. POSIX
scientific file layout/values unchanged; restores unpack and hash-check before
existing per-token receipt validation skips completed inference. Old ownership
record and partial timing profile archived; scientific identity mismatch still
blocks resume. Existing loose files are never deleted. Packed projection uses
new marginal allocation plus shared logs and preserves legacy allocation.

131-record byte-identical payload/receipt/geometry restore, repeat-publish without
duplicate shards, corrupted archive rejection and nested-command syntax checks
PASS offline. No dependencies installed, no sensor data copied, no extra inference.
Original frozen infer/evaluate/analyze source identities unchanged by packing.
Actual packed NV allocation/readback still must PASS in resumed production.
Continue under same cumulative$27/30h and original volume; no budget reset or
storage purchase. Zero investigation remains closed; corrected-only decision
and acknowledged path limitation unchanged. GitHub read-only.


## Exact storage root cause and in-place recovery —2026-11-17

Recovered NV files show GNUdu includes synthetic~1–2MB directory allocations.
The admission formula had extrapolated that fixed directory overhead per frame;
this caused both the original loose11.64GB and packed7.40GB overprojections.
This was a capacity-estimation bug; packing itself successfully saved325 new
frames.481 total predictions are durable(156loose+325packed), all preserved.

Measured regular files7,653,888B +directories7,144,960B =14,798,848B GNUdu.
Packed payload/receipt files2,931,712B, legacyloose1,198,080B. Corrected formula
projects per-frame **regular files** and per-condition directory overhead, with
unchanged20% margin+512MiB extra:3,704,241,666B vs~5.66GB budget.
Prior FAIL records retained; new admission is storage-admission-packed-v2.json.
Current owned recovery GPU reads logs before any resumed inference; fix staged
in-place, no further allocation necessary. Source numerical infer/eval/analysis
identities unchanged; only missing predictions resume after archive/hash checks.
No Zero investigation or tolerance change. TotalGPU cap remains$27, no reset.


## Corrected formal run: unattended admission PASS —2026-11-17 07:07 Asia/Shanghai

Current GPU7rp2pzrpzlagyt is actual NVIDIAL4 (compatibleAda24GB-class),$0.69/h,
EU-RO-1/originalvolume. First617s real production:2168 fresh forwards,3.51075fps,
2557 durable predictions including recovered481. Sampled GPU mean82.44%,
VRAM peak10352MiB; durable progression3.54087samples/s; allocated-size net growth
62202B/s (not physical IO bandwidth). Packed tar/NPZ/geometry readback PASS;
corrected per-frame/per-condition storage projection3.7368GB vs5.6514GB budget.
Current container RAM point sample34.77/62.00GB including cache; host RAM is not
Pod usage. Source production8f1c359, local observer2cc8ab5; no live source change.

Remaining pure inference11.70h at observed rate. Conservative planning19.46h
includes15% inference margin+6h unmeasured scoring allowance. Projected cumulative
GPU/container$14.15 incl prior attempts/reserve, not invoice; existingstorage
excluded. Balance$24.10; recommended topup$0 with20% cash margin+$2 reserve.
$27/30h cumulative cap unchanged. Independent local guard PID19412 fresh/alive,
Mac idle-sleep inhibitor active; Mac must remain powered/online for cloud deletion.
Remote deadline and balance/resource stop retain outputs; delete only ownedGPU.

Full25 grid NOT completed yet; no full-condition metric claimed in this snapshot.
Detached controller continues infer→full/early/late scores→all25 aggregation and
figures→retrieval/deletion. No new Zero, training or extra ablation. First10min
observer deliberately exits; use remoteoutputs/progress.json or guard heartbeat/
cleanup.json for current status, not its now-frozen supervision-latest snapshot.
Private latest report under recoveredroot:reports/ocamo-online-spatial-2026-11-17/
CORRECTED_ONLY_EXECUTION.md. Guard/evidence/results:
acquisition/4f26ece50ee74d679b9623da60f61ae6/{ten-minute-report.json,
unattended-admission.json,guard-heartbeat.json,cleanup.json,collected-results/}.
Last two appear on cleanup. Remote outputs remain
/workspace/results/ocamo/2026-11-17-online-spatial-formal/outputs/.
All new results unpublished; GitHub remains read-only.


## First full-population Corrected metric verified —2026-11-17 07:30 Asia/Shanghai

sigma1/seed0 completed6019/6019 unique-token predictions and official full score.
mAP68.13258160%,NDS71.11429330%,versus historical67.97043411%/70.99459409%;
differences+0.16214749/+0.11969921 percentage points. Observed cross-path loss
recovery28.1034%/30.5416%, descriptive only; inference-path limitation unchanged.
Exact metric bytes/evaluation receipt retrieved locally and match SHA256
3c07577c7b4c1674cd918ec6d24fa13022e798e353ebab2edf59b089df4bb7a8.
Full scorer303.15s,earlyCorrected91.77s,exit0. Remaining time plan about20h and
cumulative GPU/container about$15 after allowing roughly7h scoring; not invoice,
not all scoring measured. Lastbalance$24.10,topup recommendation remains$0.

Private first-result report under recovered root:
reports/ocamo-online-spatial-2026-11-17/first-result/sigma1_seed0/REPORT.md,
with exact metrics/receipts and comparison CSV/JSON. Current full-grid report:
reports/ocamo-online-spatial-2026-11-17/CORRECTED_ONLY_EXECUTION.md.
First full metric1/25 is complete; temporal subsets/condition manifest and
remaining24 conditions continue automatically on currentGPU. No full-grid means,
figures or general recovery claim yet. Production8f1c359 unchanged; no additional
resource or repeated inference. Do not create a duplicate GPU. Inspect current
progress/guard/cleanup before continuation; the first10min observer has exited.
GitHub read-only; current live$27/30h cumulative grant, $2reserve and originalvolume
retain/delete-only-ownedGPU protections remain in force.


## Ten-hour status inspection and failure cleanup —2026-11-17

At user status request, API confirmed7rp2pzrpzlagyt stillRUNNING/L4$0.69h,
balance$17.135193, account$0.709h. Remote job actually FAILED at13:02:45Shanghai
in sigma2_seed3 after8complete conditions and49,419 durable predictions.
Publisher attempted to copy an atomic .pending-* file during rename; missing
file triggered SIGTERM. Not a calibration/Zero finding. Eight full/temporal
evaluations, complete/partial manifests and logs recovered105files, hashes PASS;
raw predictions/calibration remain original volume.

Guard had falsely returned around08:00 on a404 without independent Pod absence
confirmation. This is a guard defect; GPU continued billing after job failed.
Idle~3.9h, compute estimate~$2.71, not invoice. Under existing failure-cleanup
authorization, currentGPU now stopped/deleted; GET404 AND account absence
confirmed. Originalvolume retained; account rate now$0.015h, balance$17.135193
(posting may lag). Premature cleanup/spend evidence archived; ledger corrected
to actual cleanup, without resetting27USD/30h cumulative authorization.

Local focused fixes: ignore atomic .pending-* files; do not treat exec404 as
Pod deletion; require GET+account absence; fallback to existing SSH for marker/
pause/publish when optional exec-agent unavailable; monotonic spend corrections.
Offline regression checks PASS. Resume capacity counts existing owned outputs
once within total output budget. Frozen infer/eval/analysis source unchanged.
No repeat of accepted8conditions or49,419 committed frames. Continue original
corrected-only task within remaining cumulative grant; no new study/Zero.
Latest private evidence under recoveredroot/reports/ocamo-online-spatial-2026-11-17/:
ten-hour-status.json and acquisition/4f26ece50ee74d679b9623da60f61ae6/
ten-hour-recovery/. GPU acquisition must use corrected source before resuming.
GitHub remains read-only.


## Original grant resume after status-check repairs —2026-11-17 17:12 Shanghai

Actual old failedGPU cleanup complete, rawNV data retained and105files recovered.
Sourcea84f4ab fixes atomic .pending sync race, false404 deletion, SSH marker
fallback and spend correction. Focused offline tests PASS; real newPod guard
readback PASS (Runpod exec). Original full-grid objective remains active; no
authorization reset or new scientific task. New compatibleL4 v3cu1prdq41crh,
$0.69/h, originalvolume. GuardPID39323, new attempt39a698238bce4b18ad6b7a263a3b7088.
Current controllerRUNNING, verifying/skipping recovered complete conditions.
No duplicate completed-condition inference. Remaining after actual cleanup:
GPUcompute cap$19.483021, cumulative runtime19.595h; account lastread$17.042490,
total account$0.709h. Current funds expected adequate for remaining task+$2reserve.

Read reports/ocamo-online-spatial-2026-11-17/TEN_HOUR_STATUS.md and
partial-8-condition-results.csv under recoveredroot. Current progress/guard
state belongs to39a698...; old4f26... cleanup is corrected and archived, never
use its earlier falseDeleted record as proof. Fullgrid still incomplete,8/25
complete,49,419accepted predictions before resume. No Zero, training or publishing.


## Focused operational recovery / GPU inference priority —2026-11-18

Latest check found19/25complete prediction populations(114361),18complete
full+temporal conditions. Condition19=sigma4_seed3 late-corrected evaluation
lastlogmtime1794937001, no scientific process alive. Podsystem logs showed
restarts~every50s; container exited at `groupadd: group bfbaseline already exists`.
Previous “CPU scoring still progressing” interpretation was not confirmed and is
superseded. Initial restart trigger remains unverified. PodAlert UI unavailable
(browser tool twice failed); directAlert wording UNVERIFIED.

Fixed bootstrap idempotence in-place (original backed up), preservingUID/GID20002
and readonly shell. No Pod restart API or redeploy/newGPU. Existing auto-restart
picked the fix, SSH recovered. Original controller was already gone; restored
same checkpointed controller on samePod, verified no scientific child stopped.
Sourcee803cef adds `prioritize_inference_only` prepass: trust restored/hash-verified
complete manifests, skip19durable conditions without repeated publication, run
only missing6, publish/check exact6019token populations per condition. No change
to frozen inference/calibration/model/evaluation. Original/partial scores kept.
After25durable predictions, write predictions-complete-index.json, status
PREDICTIONS_COMPLETE_EVALUATION_DEFERRED, and owned-Pod termination marker; guard
preserves/retrieves outputs and releasesGPU. Remaining CPU evaluation must use
prioritize_inference_only=False; existing evaluation receipts skip completed work.

Current first new inference sigma4_seed4 (condition20); rootPID309, sameGPU
v3cu1prdq41crh/L4,$0.69h. Verified fresh PREDICTED/COMMITTED events from
1794940088..89, GPU62%,10376MiB. Containerfree23.36GB; persistentfree estimate
4.40GB (quota-aware initialavailable minus ownedoutputdu, not misleading FUSEdf).
Remaining pure inference roughly3h, allow3–3.5h with commit/preparation. Last
balance$10.837, account$0.709h; original$27/30h/$2reserve unchanged.
No newGPU/CPU started; existing16GBCPUfc6ypwq4yajvmj remainsEXITED, Ubuntu24.04,
$0.16h. Future CPU stage must preserve frozenfocalBEVFusion runtime compatibility,
not overlay focalOS libraries ontoUbuntu24. No new data/training/Zero study.

Private current evidence:reports/ocamo-online-spatial-2026-11-17/acquisition/
39a698238bce4b18ad6b7a263a3b7088/inference-priority-status.json.
GitHub read-only.
