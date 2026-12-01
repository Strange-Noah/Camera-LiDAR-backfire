# Phase II v1.0 code candidate

Start with [the frozen protocol](PROTOCOL.md), [resource estimates](RESOURCE_PLAN.md) and the independent [Line A](LINE_A_HANDOFF.md) and [Line B](LINE_B_HANDOFF.md) handoffs.

The candidate is additive. Stage it in a disposable cloud directory alongside the existing repository checkout at the exact frozen commit. Its deployment manifest is a SHA-256 inventory. Use the existing CPU runtime where the pinned direct dependencies match. If the cloud runtime lacks an exact package, prepare the required CPU build in the disposable environment and record its complete package inventory and hashes before deployment acceptance. The Py-BOBYQA lock pins the upstream Python package. It is separate from the frozen SciPy Powell implementation. [Py-BOBYQA package](https://pypi.org/project/Py-BOBYQA/1.5.0/)

## Local synthetic checks

From the candidate directory, invoke a Python with NumPy, SciPy and Torch installed.

```bash
python -B -m unittest discover -s tests -v
python -B -m phase_ii.cli plan
python -B -m phase_ii.line_a.cloud A1 --output /path/inside/authorized-workspace/a1.json
```

## Cloud Pilot closeout and recovery

RC1 ran on the original EU-RO-1 volume `[provider identifier omitted]`. Pod `[provider identifier omitted]` is `EXITED`. Begin with the [cloud acceptance](CLOUD_ACCEPTANCE.md) and [measured receipts](records/PILOT_RESULTS.json). Restore only an explicitly authorized unfinished task. An accepted durable receipt is the entry point for dependent work.

```bash
RUN=/workspace/results/phase-ii-pilot/ocamo-phase-ii-pilot-1796031702
ARCHIVE=/workspace/project-archives/2026-11-27-cloud-migration-v1
BASE_REF=1c8191b73eedd34561733a2536c5ff2b463bbba8
sha256sum phase-ii-v1.0-cloud-pilot-rc1.tar.gz
cat "$RUN"/preflight.exit "$RUN"/a0.exit "$RUN"/b.exit
cat "$RUN"/recovery.json
```

For an authorized continuation, restore a disposable Linux checkout at the exact base ref and verify the RC1 archive digest. Extract with `tar --no-same-owner --no-same-permissions`. Verify GNU timeout and GNU time are present. Use the existing Linux CPU runtime and restore pinned missing packages into disposable scratch. The run's `linux-environment-lock.txt` records the package inventory. Then set `PYTHONPATH` for the candidate and frozen checkout, and validate them against the two original mounted archives.

```bash
export PYTHONPATH="$CANDIDATE_DIR:$FROZEN_CHECKOUT${PYTHONPATH:+:$PYTHONPATH}"
test "$(git -C "$FROZEN_CHECKOUT" rev-parse HEAD)" = "$BASE_REF"
"$CPU_PYTHON" -B -m phase_ii.deploy --checkout "$FROZEN_CHECKOUT" --archive "$ARCHIVE"
```

Inspect `a0-windows/checkpoint.json`, the five `a3-*-job/checkpoint.json` receipts and `b/*/checkpoint.json` inside the durable run root. Use `recovery-interruption-point.json` and `recovery.json` for the real B00 checkpoint comparison. A successful launcher exit covers process completion; numerical acceptance comes from the individual solver, parity and confirmation fields. The Pilot lease is closed. Any new paid run requires a fresh authorized cap, a workload deadline and an independent provider stop readback.

## Explicit jobs and recovery

Line A's CLI takes one stage and one declared training configuration. A3 uses one Loss × Descriptor cell per job. A4 takes one declared window schedule. Run A0-G only with the exact archived v1 M2-G checkpoint member. Population selection and scale fitting use the frozen Train data. See the Line A handoff for remaining experimental gates.

```bash
"$PYTHON" -B -m phase_ii.line_a.cloud A3 --checkout /path/to/frozen-checkout \
    --archive "$ARCHIVE" --execute --loss R --descriptor Xnew --output /workspace/results/phase-ii/A-R-Xnew.json
"$PYTHON" -B -m phase_ii.cli run-b B2-fixed --checkout /path/to/frozen-checkout \
    --archive "$ARCHIVE" --execute --partition validation --track 0 --cpu-seconds 600 \
    --options '{"experiment":"B04","prefix":40,"calls":32,"global_share":0.5}' \
    --output /workspace/results/phase-ii/b04-t40-validation-000
```

B stages accept one manifest track and a bounded configuration. The safe `plan` command prints IDs, budgets and pilot jobs. B checkpoints bind the candidate hash, exact track chronology, frozen population and job setup. A completed receipt is reused on rerun. A partial B2 online job restores previous observations, tracker state, cache and logical work, then processes the next observation. Restart an interrupted fixed-prefix or reference job from its bounded start if it lacks a committed substep. Keep original receipts and use an isolated result directory for any new configuration. The final report distinguishes full within-job resume from deterministic restart.

The first Test job requires a separately frozen Validation selection receipt with candidate, population and selected job identity. The split is the v1 exposed Test set. Independent confirmation requires a future study. Dynamic CARLA Oracle weights require an independently verified correspondence.

## Efficiency candidate and real-time protocol

The independent candidate and measured receipts are in `/workspace/results/phase-ii-formal/ocamo-phase-ii-formal-1796049877/efficiency-v11`. Check the bundle against `phase-ii-efficiency-v11-candidate.sha256` and use the candidate's own deployment manifest. Run `phase_ii.deploy` against the original checkout and accepted archives. Retain RC1 job artifacts and checkpoint identities.

The opt-in `OCAMO_EXACT_TRAIN_CACHE` location is disposable local Pod scratch. Estimate full cache bytes before setting it on training. The cache only supports A3/A4 Train and Validation inputs and keeps the original numerical precision. Validate the specific checkpoint continuation before switching an existing formal run. See [training audit](TRAINING_EFFICIENCY_AUDIT.md).

The v1.1 protocol adds real-time primitives and separate smoke receipts. See [real-time budget protocol](REALTIME_BUDGET_PROTOCOL_v1.1.md) for timestamp policy, statistical freezes and remaining rollout gates. Continue to reuse accepted fixed-FEU results.

The acceptance CPU Pod is stopped. Restore from the separate epoch 16 checkpoint and frozen CPU budget listed in [Efficiency v1.1 acceptance and recovery](EFFICIENCY_V11_ACCEPTANCE.md). Check the candidate and checkpoint digests and re-establish exact scratch within capacity. Reuse existing fixed-FEU per-case receipts when continuing the comparator. True-time B2/B12 use the development budget freeze and separate state-recovery gates.
