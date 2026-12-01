#!/bin/bash
set -euo pipefail
run="$1"; deadline="$2"
root=/tmp/ocamo-phase-ii-rc1
py="$root/python-pilot"
base="$root/base"
archive=/workspace/project-archives/2026-11-27-cloud-migration-v1
accepted="$(dirname "$run")/ocamo-efficiency-acceptance-1796058026"
export OCAMO_EXACT_TRAIN_CACHE=/tmp/ocamo-staged-exact-cache
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$base"
mkdir -p "$run/line-a" "$run/auxiliary"
mapfile -t cores < <("$py" -B -c 'import os; print(*sorted(os.sched_getaffinity(0)),sep="\n")')
(( ${#cores[@]} >= 8 ))
export A_WORK_CPU_SET="${cores[0]},${cores[1]},${cores[2]},${cores[3]}"
printf '%s  %s\n' c91d61417bf316b84399bb315f8e4910b02dbff3224aebae0580854da353fc24 "$accepted/A-G0-X0.pt" | sha256sum -c
if [[ ! -e "$run/line-a/A-G0-X0.pt" ]]; then
  cp "$accepted/A-G0-X0.pt" "$run/line-a/A-G0-X0.pt"
fi
job() {
   local loss="$1" desc="$2" out="$3"; shift 3
   [[ ! -e "$run/BUDGET_STOP" ]] && (( $(date +%s)+60<deadline )) || return 124
   if [[ -s "$run/line-a/$out.json" && -s "$run/line-a/$out.exit.json" ]] && grep -q '"exit_code":0' "$run/line-a/$out.exit.json"; then return 0; fi
   local rc=0
   taskset -c "$A_WORK_CPU_SET" "$py" -B -m phase_ii.line_a.cloud A3 --checkout "$base" --archive "$archive" --execute \
      --cpu-threads 1 --loss "$loss" --descriptor "$desc" --epoch-budget 30 "$@" \
      --output "$run/line-a/$out.json" >"$run/line-a/$out.log" 2>&1 || rc=$?
   printf '{"exit_code":%s}\n' "$rc" >"$run/line-a/$out.exit.json"
   return "$rc"
}
# Two independent queues, same frozen population and budget.
taskset -c "${cores[0]},${cores[1]}" setsid bash -c 'exec "$@"' _ "$py" -B -m phase_ii.line_a.cloud A3 --checkout "$base" --archive "$archive" --execute \
    --cpu-threads 1 --loss G0 --descriptor X0 --epoch-budget 30 --output "$run/line-a/A-G0-X0.json" \
    >"$run/line-a/A-G0-X0.log" 2>&1 &
g0=$!
export -f job
export py base archive run deadline
setsid bash -c 'job R X0 A-R-X0 || true' >"$run/line-a/R-queue.log" 2>&1 &
r=$!
printf "%s %s\n" "$g0" "$r" > "$run/INITIAL_TRAIN_PIDS"
while kill -0 "$g0" 2>/dev/null || kill -0 "$r" 2>/dev/null; do
  if [[ -e "$run/BUDGET_STOP" ]] || (( $(date +%s) >= deadline )); then
    kill -TERM -- "-$g0" "-$r" 2>/dev/null || :
    break
  fi
  sleep 5
done
code=0; wait "$g0" || code=$?
printf '{"exit_code":%s}\n' "$code" >"$run/line-a/A-G0-X0.exit.json"
wait "$r" || :
# Wait only for the predeclared auxiliary launcher to be staged, with a bounded handoff.
for ((i=0;i<60;i++)); do
   [[ ! -e "$run/BUDGET_STOP" && ! -e "$run/CONTINUATION_READY" ]] || break
   sleep 5
done
if [[ -e "$run/CONTINUATION_READY" && ! -e "$run/BUDGET_STOP" ]]; then
   bash "$run/continuation.sh" "$run" "$deadline"
fi
