#!/usr/bin/env bash
# Run only on an already authorized CPU allocation. This script does not provision or stop Pods.
set -euo pipefail
if [[ $# != 4 || ${PHASE_II_PILOT_AUTHORIZED:-} != yes ]]; then
    echo "Usage after CPU pilot authorization: PHASE_II_PILOT_AUTHORIZED=yes bash pilot.sh CHECKOUT PYTHON ARCHIVE OUTPUT" >&2
    exit 2
fi
checkout=$1
python=$2
archive=$3
output=$4
case "$output" in
    /workspace/results/phase-ii-pilot/*) ;;
    *) echo "Provide an isolated durable pilot output directory" >&2; exit 2 ;;
esac
if [[ "$output" == *'/../'* || "$output" == *'/..' ]]; then
    echo "Invalid output path" >&2
    exit 2
fi
mkdir -p "$output"
export PYTHONPATH="$PWD:$checkout"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export MPLCONFIGDIR="$output/matplotlib-cache"
# The provider termination deadline is set and verified before launch.
# This earlier deadline leaves time to flush receipts and confirm termination.
: "${PHASE_II_WORK_DEADLINE_EPOCH:?set the approved workload deadline}"
[[ "$PHASE_II_WORK_DEADLINE_EPOCH" =~ ^[0-9]+$ ]] || exit 2
bounded() {
    local planned="$1" name="$2" remaining code=0
    shift 2
    remaining=$(( PHASE_II_WORK_DEADLINE_EPOCH - $(date +%s) ))
    if (( remaining <= 5 )); then
        printf '125\n' >"$output/$name.exit"
        return 125
    fi
    if (( remaining < planned )); then planned="$remaining"; fi
    timeout --kill-after=3 "$planned" /usr/bin/time -v -o "$output/$name.resources" "$@" \
        >"$output/$name.log" 2>&1 || code=$?
    printf '%s\n' "$code" >"$output/$name.exit"
    return "$code"
}
bounded 180 preflight "$python" -B -m phase_ii.deploy --checkout "$checkout" --archive "$archive"
bounded 420 a0 "$python" -B -m phase_ii.line_a.cloud A0 \
    --checkout "$checkout" --archive "$archive" --execute --pilot --descriptor Xnew --output "$output/a0.json" || :
for variant in G0 R M C M-soft; do
    objective="$variant"
    extra=()
    if [[ "$variant" == M-soft ]]; then
        objective=M
        extra=(--tau 0.1)
    fi
    bounded 156 "a3-$variant" "$python" -B -m phase_ii.line_a.cloud A3 \
        --checkout "$checkout" --archive "$archive" --execute --pilot --loss "$objective" \
        --descriptor Xnew --epoch-budget 1 --output "$output/a3-$variant.json" "${extra[@]}" || :
done
bounded 1200 b "$python" -B -m phase_ii.cli run-b pilot-b \
    --checkout "$checkout" --archive "$archive" --execute --partition train --a0-pilot \
    --track 0 --cpu-seconds 1100 --output "$output/b"
