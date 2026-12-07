> For the current formal delivery and prior-stage evidence, see the [OCaMo research index](RESEARCH_INDEX.md). The historical handoff below remains available.

# OCaMo handoff — 2026-11-09 executed checkpoint

## Current research handoff · OCaMo Ceiling Phase II

Use the [Phase II archive](studies/ocamo-phase-ii-2026-12-02/README.md) on `noah/ocamo-experiments` for the frozen protocol, exact source provenance, numeric evidence, and restricted-asset recovery. [GitHub First](../CLOUD_ARCHITECTURE.md#github-first-publication-gate) governs validation and closure. Line A Test is isolated from all Line B strategy selection. The historical baseline checkpoint below remains the reference for the earlier original-method work.

Latest status: **Gate A FAIL; Gate B NOT RUN; authorized CPU GET-confirmed EXITED**.
Read FULL_METHOD_RESULTS.md and the final milestone below before continuing.

Development branch: noah/ocamo-baseline. The exact checkpoint is the commit containing this document (`git log -1 --format=%H -- docs/ocamo/HANDOFF.md`); the final handoff provides its direct commit link. Foundation:f9acebc5b39076138b656315476a667f339d6109. noah/ocamo-experiments remains reserved at its initial95c3fa452a749a4d88a788413ea8af1ac137a517; no automatic integration or weighting work occurred. Protected historical branches remain unchanged.

## Completed and verified

- Resumed only the authorized existing CPU Pod,2vCPU/4GB, retained original network volume, verified direct SSH and real image/LiDAR/checkpoint file availability.
- Obtained author CARLA data directly on remote storage under explicit authorization. No Mac bulk data copy.
- Built isolated Python3.12.3 CPU venv; installed imports passed and exact lock retained. BEVFusion environment untouched.
- Ran unchanged pinned official OCaMo and LTO drift,1500 observations each, repeated each exactly. Trajectory arrays match exactly. Both monitoring examples,200 observations each, are finite.
- Implemented a separate real nuScenes adapter,3 fixed scenes ×2 seeds ×40 keyframes.240 finite sequential estimates, genuine chronology, reset/burn-in checks and exact repeated estimates. Ring-aware feature ordering and projection are explicit adaptations; original optimizer and unweighted objective formula are preserved.
- Exported real correction records, verified SO(3), composition, unchanged translation, independent residuals and exact inverse oracle. Remote clean overlays exist; the latest diagnostic milestone below records inspection of the improving and diverging scene overlays.
- Stopped the authorized Pod and independently confirmed EXITED; other Pod stayed EXITED; persistent volume retained. Approximately24.80min elapsed, estimated compute0.02480USD excluding storage; not final billing. No new Pod, GPU, or active workload remains.

## Scientific outcome and blockers

Official OCaMo mean post-burn residual0.126411°, LTO all-frame mean0.085186°; signs/curves qualitatively follow authors' examples. Exact author numeric comparison and full paper benchmark reproduction are not established. On nuScenes3/6 final estimates improve and3 worsen, with clear drift on one scene. Mean initial0.575351° becomes1.135441° final. Finite execution is accepted; stable general convergence is not. Do not use a favorable early checkpoint to override final results.

The remaining blocker is scientific reliability; the directional milestone below completed the limited improving/diverging overlay inspection. No baseline optimizer/loss change, feature redesign, weighting or GPU recovery run was made to hide those failures. Future weighting remains unimplemented and requires an agreed observable-feature mapping.

## Reproduction and retained artifacts

Read RESULTS.md, SETUP.md and CORRECTIONS.md. Code:ocamo/tools/run_official.py, nuscenes_minimal.py and check_run.py. Config:ocamo/configs/minimal.json. Exact dependencies:ocamo/requirements-cpu.lock.txt. Commands and fresh-output layout are documented in SETUP.md. Small JSON/line graphs are in docs/ocamo/results; raw numerical trajectories, sensor overlays and correction records remain remote at `/workspace/results/ocamo/2026-11-09-first-baseline`. Official source/data/venv stay at `/workspace/staging/ocamo`; existing nuScenes and checkpoints remain in original documented locations. Reuse them rather than download again.

Private local execution/access logs and cleanup evidence stay in the existing local OCaMo session reports, outside Git. No credentials, resource IDs or private host configuration are published. An initially rejected credential-export guard was not executed; the approved local stop guard and explicit early stop achieved resource closure. A wrapper LTO burn-in labeling bug was corrected in the repeat; trajectories were unchanged and original raw evidence retained. All material failures/limitations are in RESULTS.md.

## Next permitted action

The latest full-method scope below supersedes the earlier review-only next step. Any new paid session needs explicit authorization; do not restart automatically. No S3 infrastructure is a prerequisite. Preserve existing results and the two OCaMo branches; no task branches or back-merges.

## Latest code-first/directional milestone — 2026-11-09

Continue from this document's commit; reviewed scientific baseline remains immutable d8b86b5df9bd19deb08a726b8000487acbc7ee3e. See CODE_DIRECTIONAL_REVIEW.md and ocamo/diagnostics/directional.py. No estimator/feature/injection change was made. True LiDAR-axis optimizer correction varies slightly under fixed camera-local injection: maximum pairwise0.014290° in the improving scene,0.003746° in the diverging scene (both original seeds measured). This is below the0.057296° finite-difference step and insufficient alone to explain >2° drift. Selected-frame direct matrix/objective checks passed; two existing overlays were privately inspected. Diverging-scene image edges are much denser/noisier; feature correspondence remains an adaptation limitation.

After essential geometry checks, fixed0.5° directions (6 signed axes+8 diagonals), indices0/19/39 in frozen improving scene-2 and diverging scene-3,21 alpha positions produced84 paths/1764 evaluations. Clean endpoint preferred27/42 versus21/42; clean path minimum20/42 versus17/42.26/42 matched direction/frame-position preferences differ across scenes. Directional/scene-dependent objective preference is observed, not a proof of population bias or optimizer-only failure. No weighting conclusion or tuning is warranted. Details, feature counts, plots and all tables are versioned under docs/ocamo/directional. No full-sequence optimization was run.

One authorized30-minute CPU resume session was used; initial400 was followed by one successful retry. Stopped and GET-confirmed EXITED within6.48 minutes; volume retained. Estimated compute upper0.00648USD excluding storage, not final billing. No resources remain running from this task. Raw remote diagnostics are under /workspace/results/ocamo/2026-11-09-directional; old runs unchanged. Public artifacts omit sensor overlays and resource/account identifiers. No new branches or experiment-branch merge.

Next: review feature/crop/noisy-edge mechanisms before proposing modifications; if a focused update diagnosis is requested, use recorded states rather than changing optimizer rules. Fresh paid execution needs authorization. Do not automatically launch feature changes, weighting, a different optimizer or calibration architecture.

## Latest full-method implementation milestone — 2026-11-09

New user scope: faithful Gate A reproduction before any high-sigma Gate B.
Continue from the commit containing this section (`git log -1 --format=%H --
docs/ocamo/HANDOFF.md`); prior verified diagnostic source/results remain
f338b966a272a8fd89e3973e5402d5a08947285e. Read FULL_METHOD.md for the paper-to-code
checklist, fixed populations, explicit MATLAB/Python differences and pending gates.

Separate code is under ocamo/full_method. It reconstructs range/intensity/gap
corners, physical camera-local right corrections, the paper kernel objective,
MATLAB-style averaged burn-in/adaptive updates, 42 quality features, automatic
labels and binary LogitBoost. Training ranks3..14, validation15..18, previous
evaluation0..2 and held-out19..21 are fixed before new losses. Seeds0/1, sigma.5
per-axis reuse prior perturbations. True higher-frequency samples are used only
if sensor files exist; no artificial repetition or scene concatenation.

Eight focused local NumPy tests PASS. Real Canny/KDTree checks, physical corner
inspection, official CARLA regression, new labels/model and convergence execution
are not run. Exact original preselector assets/settings are absent in the pinned
public source; reconstruction choices are documented, not called numerical identity.
Gate A UNVERIFIED; Gate B NOT RUN. No new convergence figures exist yet.

Only a read-only resource check occurred: existing2vCPU/4GB CPU remains EXITED,
rate0.06USD/hour, original network volume still mounted at /workspace. Proposed
next authorization is at most90 minutes /0.09USD compute excluding existing
storage, with stop/readback on completion or failure. Reuse original data, CARLA,
official checkout and CPU venv. No new dependency, download or resource is needed
by this implementation; do not start without a fresh explicit authorization.

After authorization: unchanged official regression; runtime tests and six-frame
feature/oracle/KDTree checks with private overlays; inspect fixed inventory; train
scene-disjoint preselector; run paired three-method Gate A comparison and prefix
plots. Stop on invalidating checks, missing required populations, degenerate
training or unreliable convergence. Record the actual result commit. Do not run
Gate B merely because trajectories are finite. Historical branches, frozen minimal
code and original scientific results remain untouched.

## Latest Gate A execution/result milestone — 2026-11-09

Actual remote source:1e6b7a1915ed5c2b47bc40aeff41c205ba6f8ea9, following the
reviewable implementation d75ac5855bef43d5fa8fa1bb3637c01ed99c0f4b. Final report
and reporting fix are in the commit containing this section (`git log -1
--format=%H -- docs/ocamo/FULL_METHOD_RESULTS.md`). Raw source hashes/results
preserve the execution identity; no experimental rerun followed the reporting fix.

Official1500-frame CARLA regression exactly matches accepted arrays. Eight runtime
tests and six fixed real-frame matrix/brute-kNN checks PASS; six private overlays
were inspected with limited structural correspondence and noisy-return caveats.
The old minimal replay matches240 accepted observations to1.86e-11 degrees.

Scene-disjoint LogitBoost training96 frames/12 scenes; threshold validation32/4.
Classifier accuracy54.17% in scene folds and43.75% on validation, both below their
majority-label references. Fixed six-scene/two-seed comparison produced1446 rows:
minimal6/12 improved, full/no-preselection9/12, full/preselection8/12 with2/12
no-update cases. Mean final errors0.832587/0.516814/0.540137 degrees from shared
mean initial0.692569. Preselection has0–28 valid updates; only4/12 reach20, and
median final/initial.830451 fails the predeclared.75 bound. Gate A FAIL; no high
sigma, Conditional Weighting, optimizer tuning or BEVFusion recovery followed.

All evaluation scenes have40–41 genuine observations over19.4–19.75s. LiDAR
sweeps exist but non-keyframe camera files are absent in the three inspected roots;
no high-frequency repetition/download was substituted. Prefixes use original
trajectories. More acquisition time is unavailable here and cannot be assumed to
resolve observed drift. Current reconstruction is not an accepted full-paper model.

Preserved raw summary incorrectly marked two held-state roundoff differences as
improvements. Final CSV/report classify NO_VALID_UPDATE; future summary code now
requires a real update and1e-8-degree reduction. Current local tests9 PASS; runtime
scientific source/tests remain the recorded8-test version. Actual values unchanged.

The authorized CPU was stopped/GET-confirmed EXITED after at most795.35 seconds,
estimated compute upper0.01326USD at0.06/hour, excluding storage/not final invoice.
Original network volume retained. No resource/config replacement or dependency
install. Private access/cleanup logs and overlays stay local, outside Git. Remote
raw results remain /workspace/results/ocamo/2026-11-09-full-method-gate-a; published
small artifacts are docs/ocamo/full_method/executed. Old results unchanged.

Next smallest scope: validate reconstructed42-D features/LogitBoost on independent
training/validation data before calibration changes; resolve existing high-frequency
camera availability separately if needed. Do not tune on final scenes, start Gate B,
resume compute or download data without a new agreed scope/required authorization.
All historical/main/teammate/ocamo-experiments branches remain untouched.

## Support and preselection follow-up — 2026-11-13

Base checkpoint 85f489a840a65bacbbe139b9781fc062faac58e0. Both stages completed.
[Support Selection](SUPPORT_ABLATION.md) found equal dynamic/oracle endpoint
wins (18/24), 98.69% nominal-to-clean overlap and no fixed-runtime benefit.
Four fixed-support trajectories exceeded the certified probe range.

[Preselection training and validation](PRESELECTION_STUDY.md) audited 150
development scenes plus six frozen online scenes, then trained on up to 1,440
frames. Independent runtime test balanced accuracy reached 61.66–62.00% at
the 40% validation rejection target. Accepted frames more often favored clean
alignment, but only 5/12 online trajectories improved with preselection versus
9/12 without it. Two preselected runs had zero valid updates. Keep the full
unweighted OCaMo baseline with dynamic support and preselection disabled.

The first audit hit the CPU container memory limit. Streaming metadata resolved
it within the same authorized session. The CPU is confirmed EXITED. Compute
estimate $0.01567 excluding storage. Raw artifacts stay on the volume.
The local reports, plots, validation records and source hashes are unpublished.

## Unified short-sequence protocol — 2026-11-16

Current requested scope supersedes prior diagnostic gates. See
[shared protocol](UNIFIED_SHORT_BENCHMARK.md). New local drivers freeze 40
observations, persistent camera-local error, shared vectors across CARLA/nuScenes,
development/final populations and seeds. C0 retains its existing model. The audited
90-scene training population supports up to 3,609 unique keyframes, short of C1
by 1,391 frames. Extend C0 cumulatively on those scenes and retain the fixed
validation/classifier-test partitions. No new numerical recovery results exist yet.
Phase 3 is in current scope once checkpoint and core comparisons execute.
The user authorized the original CPU for90 minutes/$0.09 on2026-11-16. Runpod rejected resume with HTTP402 due to low account balance. A read confirmed EXITED and the unused guard was disabled. Cached C0 first40 summaries are in docs/ocamo/unified. New checkpoint/CARLA/noise execution awaits account funding. New artifacts remain local and unpublished.


## Unified short-sequence execution completed — 2026-11-16

Read [UNIFIED_SHORT_RESULTS.md](UNIFIED_SHORT_RESULTS.md). All experiments
use40 real observations and fixed camera-local errors. C0 is unchanged.
C_available adds2,169 unique observations, totaling3,609 in90 scenes and7,218
sensor files. Further checkpoint targets require more actual training pairs.
Validation confusion totals are unchanged (62.08% accuracy,70.50% balanced).
The predefined larger-checkpoint tie rule selected C_available.

Development improved counts are4/6 Off,2/6 C0 On and2/6 C_available On.
Final matched comparison improved5/6 for adapted official CARLA, nuScenes Off
and selected On. Mean final errors are0.517754°,0.559031°,0.543035°.
All six noise levels0.5/1/2/3/4/5° executed on frozen final scenes/seeds.
At sigma>=2°, neither nuScenes arm recovers within1° in any of six trials.
Retain the full dynamic-support, preselection-Off reconstruction as main baseline.

Execution base85f489a840a65bacbbe139b9781fc062faac58e0 plus17 verified source hashes.
108 trajectories/4,320 paired observation evaluations. No model tuning used
final trajectories. Both final groups had historical exposure, recorded in protocol.
Raw data remain /workspace/results/ocamo/2026-11-16-unified-short. Local artifacts
are docs/ocamo/unified/executed. GitHub publication remains unauthorized.

After funding, original CPU completed within758.68 seconds and was GET-confirmed
EXITED. Estimated compute upper$0.01265 excluding storage. Full documentation,
models, figures, sensor manifests and current local source preserve this milestone.


## Final Preselection investigation closed — 2026-11-16

See [final results](FINAL_PRESELECTION.md). Started from local bf1d3c2.
Current mounted data under the unchanged pipeline supply exactly3,609 unique
training frames/90 scenes; target10,000 shortfall6,391. No additional eligible
frames/scenes exist in the three metadata-bearing roots checked. Validation/test
480+480 and six online scenes stayed frozen and scene-disjoint. Reused the exact
maximum-valid checkpoint (SHA256 b3b056dbf24c012d1aa0c22458f45a4379c0f003c81805bb86527ed59bd99301),
then immediately executed12 paired40-frame On/Off trajectories. No redundant
training, CARLA/noise reruns, downloads, new dependencies or cloud resources.

Classification equals the previous3,609 model on identical populations: validation
BA70.50%, test BA59.67% (clean features). Final-group Off/On mean errors
0.559031°/0.543035°, both5/6 improved. Development0.476650°/0.548309°,
4/6 versus2/6 improved, On two zero-update trajectories. Combined Off/On mean
0.517841°/0.545672°, improved9/12 versus7/12. No consistent On advantage;
no inference about unavailable10k training. Keep primary baseline Preselection Off.

Frozen model/config/manifests, classification, paired histories/CSV, comparison
figure and essential verification: docs/ocamo/final_preselection/. Raw remote:
/workspace/results/ocamo/2026-11-16-final-preselection/executed.
Authorized original CPU90min/$0.09 completed, explicitly stopped and independently
confirmed EXITED; upper estimate$0.00553 excluding storage. Original volume retained.
Local-only results; no GitHub mutation. Preselection investigation is closed.
Stop here; do not train further or start new ablations/robustness experiments.


## 200-scene extension completed —2026-11-16

New user request superseded prior closure for this single extension. Base9379e94.
Read [acquisition and final results](SCENE_EXPANSION_200.md). Preallocated200 unused
official-training scenes160/20/20, zero overlap with all old populations; actual
scene names confirmed. Acquired8,027 CAM_FRONT/LIDAR_TOP keyframe pairs (16,054
files), streamed44.873GB compressed, retained6.731GB payload; no tgz retention,
existing data deletion, duplicate copies, new resources or storage expansion.
Dataset /workspace/datasets/nuscenes-ocamo-200; original full metadata reused.

Exactly one unchanged42-D/100-round LogitBoost checkpoint:10,000 unique frames,
250 scenes (3,609+6,391);36 additional acquired training frames not fitted.
Validation1,278/50 scenes, test1,282/50, originals480+480 unchanged. Allocation
seed0; deterministic learner has no random seed; benchmark seeds0/1. Model SHA256
26bbdc9b6b12d6abd20364aac5afc8f7faf716983e5994aa356848019a722c25.
Frozen manifests/config/model/classification/paired results/source hashes/figure:
docs/ocamo/scene_expansion_200/executed/. Acquisition and scene identities in
scene_expansion_200/acquisition/. Full raw labels/results remain remotely under
/workspace/results/ocamo/2026-11-16-scene-expansion-200.

Matched40-frame Off/old-On/new-On executed on both frozen online populations.
Combined mean final errors 0.517841°/0.545672°/0.579349°;
improved 9/12 / 7/12 / 6/12. Old-Off/On and original classifier metrics reproduced.
No CARLA/support/noise reruns or method changes. All prior frozen results intact. New enlarged-test clean BA61.34% versus59.70%
old; original-test BA62.98% versus59.67%. Online recovery worsens despite
classification gains; keep Preselection Off as primary frozen calibration baseline.

OriginalCPU authorized3h/$0.18, stopped and GET-confirmedEXITED.
Estimated upper compute$0.05137 excluding existing storage.
Original150GB volume retained. Results local/unpublished; no GitHub mutation.
Requested acquisition/training/evaluation complete. Stop; no further training or
ablations. Keep model checkpoints and Off baseline frozen for subsequent decisions.


## Acceptance-threshold sweep completed —2026-11-16

Read [threshold sweep](THRESHOLD_SWEEP.md). Base6a01578. Both frozen models,
Gaussian objective, dynamic support and optimizer unchanged. Seven settings/model
were frozen from respective validation scores before online execution: original,
q30/q20/q10/q05/q01, accept-all. Same12x40 trajectories.168 trajectories executed;
240 image/LiDAR preparations,480 feature computations with memoization. Original
thresholds and accept-all reproduce all prior per-frame histories exactly.

Relaxing thresholds increases acceptance/updates but recovery is nonmonotonic.
New q10 at92.50% acceptance gives0.535634° versus old q20 at93.33%0.548936°;
limited regional new-model benefit, not consistent. Every genuinely selective
setting has pooled mean error above Off0.517841°. Over-rejection contributes to
lost updates but is not established as the primary cause. No optimum/independent
improvement claim; keep primary baseline Preselection Off. Old finite q01 accepts
all observations, so its equality to Off is not a filtering benefit.

Numeric grid, pooled and split tables, per-trajectory initial/final histories,
score caches, three plots/combined figure and verification in
 docs/ocamo/threshold_sweep/executed/. Raw remote
/workspace/results/ocamo/2026-11-16-threshold-sweep/executed.
Original CPU authorized30min/$0.03, stopped and GET-confirmedEXITED; estimated
upper compute$0.00719 excluding existing storage. Original volume retained.
Models and all prior scientific outputs intact. Local only; no GitHub mutation.
Stop after this sweep; no training, additional grid tuning or new ablations.

## Six-camera per-frame online Spatial integration — 2026-11-16

Read ONLINE_SPATIAL.md; it is the current execution record. User's sequential
six-camera protocol supersedes scene-final correction. Baseline38764c3 unchanged;
work on existing noah/ocamo-experiments. Exact25 original manifests verified.
Six independent trackers and same-observation geometry adapter implemented.
Focused synthetic geometry PASS; actual CPU two-scene component completed:
79 samples,474 camera observations,354 updates,10/12 improved,2 worsened,
no zero-update trajectories. This does not establish detector recovery.

Original sigma1_seed0 prediction archive verified/read, required seven handoff
members recovered into the new remote e2e/original-reference directory.
GPU inference, strict zero gate, standard subset/full scoring and five-figure
analysis entrypoints prepared; syntax checks only. Detection/evaluation NOT RUN.
Full25 grid and its five figures remain unexecuted and NOT paid-authorized.

Latest live stock has no RTX4090 at original-volume EU-RO-1; no GPU POST was
submitted. Both existing CPUs GET-confirmed EXITED. 16GB CPU container failed to
become ready and stopped; original CPU used remainder of prior grant to recover
reference. Approx cumulative original CPU$0.02319/30min cap, new16GB$0.02286/45min
cap, no GPU charge; estimates exclude existing storage. Small pilot authorization
remains limited to two scenes/sigma1_seed0 and total$1.15, not the full grid.
Do not silently switch GPU/region or create storage.

Private supervisor, guard, bootstrap and latest code patch under recovered-root
reports/ocamo-online-spatial-2026-11-16/e2e. Remote staged overlay is older: apply
pending-code-update.json and verify hashes before launching the pilot. Original
CPU receipts remain frozen; future full calibration uses a new source-versioned
namespace. No GitHub publication authorized; all new integration work unpublished.


## Formal preparation —2026-11-17

Read online_spatial/FORMAL_READINESS.md. Existing99cd713 is the entry checkpoint.
New operational sources prepare readonly detached inventory, calibration admission,
formal job resume/persistence/telemetry, cached-original subset scoring, scientific
summary and independent lease guard. Syntax and bounded-authorization/filter tests
passed; no formal runtime PASS. Existing two-scene zero gate remains unexecuted.
Full CPU trajectories and live storage access remain incomplete. All CPUs EXITED;
no new resource started/created. Existing small grant does not authorize full25.

Local detached monitor30s/24h is RUNNING, acquisition disabled. Private state:
recovered-root reports/ocamo-online-spatial-2026-11-17/inventory. STOP file or
SIGTERM stops it; Mac must remain awake/online. Formal grant proposal is disabled
at reports/ocamo-online-spatial-2026-11-17/authorization-proposal.json. Proposed
originalCPU24h/$1.44 plus GPU30h/$27 = combined$28.44 excluding existing storage;
48h acquisition window. Do not enable without explicit user approval. Preserve
all old outputs; no GitHub publication. Operational bridge to auto-acquire/deploy
still needs connection/verification under a valid grant and CPU-ready receipt.


## CPU execution and B64 restoration —2026-11-17

Latest FORMAL_READINESS.md supersedes earlier unapproved-CPU/partial-runner notes.
User explicitly approved only originalCPU24h/$1.44. It is RUNNING full25-condition
calibration from immutable package2c0bff459bce; don't change live CPU source or
reset its deadline. Private full-cpu/CPU_STATUS.md reports live committed counts;
guard retrieves final admission/space metadata then stops and GET-verifies CPU.
Readonly30s inventory stays active through its original deadline. Formal GPU
budget remains unapproved; automatic acquisition bridge is prepared, not started.

Fresh physical inputs:42133 OCaMo keyframe files and53215 detector LiDAR paths
including selected sweeps readable, zero missing; free conservative7.1788GB before
calibration.25 original archive headers/receipt hashes/shard sizes accessible.
Full-grid storage still awaits actual pilot allocation projection; no expansion.

Historical A64/B64 recovered:56.50565/28.92979s,1.95320x; throughput PASS but strict
boxes3d FAIL_UNCHANGED, overallINCONCLUSIVE. New source keeps4 workers/prefetch2,
restores original bounded writer via compact commit adapter, verifies geometry
and skips verified cached preprocessing. Existing CPU roundtrip/queue/cache tests
PASS; GPU prediction equivalence/throughput NOT VERIFIED. No tolerance waiver,
new benchmark, training or scientific-method change. GPU bridge/lease/publisher
control tests are offline only. See readiness report for exact gate sequence.
No GitHub mutation. Frozen baseline and all prior outputs remain unchanged.


## CPU preprocessing accepted and stopped —2026-11-17

Read latest FORMAL_READINESS.md and private full-cpu/ACCEPTANCE.json. All25×150
scene-condition chunks complete:3750,150475 states,902850 camera observations;
each condition6019 samples,150 scenes, admission PASS.343092799B compressed
trajectories retained at /workspace/results/ocamo/2026-11-17-online-spatial-formal/calibration.
Final metadata retrieved locally; original CPU GET-confirmed EXITED.7517.15s upper
runtime; compute estimate$0.125286 (<$1.44), not invoice; original volume retained.
Post-CPU conservative free6755383808B. No further CPU restart needed for preparation.

B64 asynchronous writer restored at source checkpoint4b7af32; CPU queue/cache/
geometry tests PASS, historical performance PASS versus numerical FAIL preserved.
Prepared GPU bridge remains disarmed: formal GPU$27 approval, actual zero replay,
corrected inference, persistent-filesystem allocation measurement and first10min
production supervision pending. GPU lifecycle is not accepted from mocks.
Do not treat local-home allocation as persistent-volume allocation. Readonly
inventory30s continues through original deadline. No GPU created, no GitHub changes.
Container-credential API probe was blocked by automatic approval; only accepted
standard local account auth was used for final CPU cleanup. No bypass attempted.


## Results recovered after interval —2026-11-17 04:50 Asia/Shanghai

Verified local final-artifacts envelope SHA against ACCEPTANCE.json; CPU result
remains accepted, not rerun. Fresh standard-account reads confirm both historical
CPUs EXITED and original p6vb29fmlu150GB/EU-RO-1 volume present. Full trajectories
remain at the accepted remote path; local records contain final metadata rather
than343MB trajectory duplication. Latest FORMAL_READINESS.md records completed
CPU counts and capacity. GPU stage/detection metrics still not executed and its
$27 authorization remains pending. Current inventory continues read-only through
configured deadline. No cloud mutation or GitHub publication during recovery.


## GPU authorized with live-balance reserve —2026-11-17

User explicitly authorized one-at-a-time compatible Secure EU-RO-1 GPU,>=24GB,
<=$0.89/h, cumulative30h /$27 incl30GB container, original volume retained.
Current funds initially verified$9.5300287542, baseline account burn$0.015/h.
Top-up promised after10min real formal inference; it never resets the$27 cap.
Reserve$2, pause trigger$2.10, balance poll60s, stale-read limit600s. Source guard
requests a frame-boundary queue drain, persists partial progress and deletes owned
GPU on reserve/limit/failure/completion. Cumulative spend/runtime ledger is carried
across a funded resume; accepted predictions remain reusable by receipts.
Budget/ledger policy unit checks PASS; live GPU run not yet claimed. Only standard
local account credentials are used; no container-credential probing. GitHub read-only.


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
