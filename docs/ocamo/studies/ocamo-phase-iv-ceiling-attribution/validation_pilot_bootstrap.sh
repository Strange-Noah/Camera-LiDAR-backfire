#!/bin/bash
set -euo pipefail
tmp=$1
out=$2
end=$3
training=/workspace/results/phase-iii/ocamo-phase-iii-a-ii-1796206092
formal=/workspace/results/phase-ii-formal/ocamo-phase-ii-formal-1796049877/efficiency-v11
cd "$tmp"
mountpoint -q /workspace
chmod 700 "$out"
tar --no-same-owner --exclude='._*' -xzf base.tar.gz
test "$(git -C base rev-parse HEAD)" = 1c8191b73eedd34561733a2536c5ff2b463bbba8
(cd "$formal" && sha256sum --check phase-ii-efficiency-v11-candidate.sha256)
tar --no-same-owner -xzf "$formal/phase-ii-efficiency-v11-candidate.tar.gz"
tar --no-same-owner -xzf source.tar.gz
tar --no-same-owner -xzf pilot.tar.gz
tar --no-same-owner -xzf pilot-cache-reference.tar.gz
cp frozen_execution.py phase_iii/execution.py
py=/workspace/staging/ocamo/venv-cpu/bin/python
export PYTHONPATH="$tmp:$tmp/Phase_II:$tmp/base:$tmp/deps"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mapfile -t missing < <("$py" -B - "$tmp/Phase_II/requirements-cloud.txt" <<'PY'
import importlib.metadata as m,sys
for row in open(sys.argv[1]):
 row=row.strip()
 if not row or row.startswith('#'):continue
 name,version=row.split('==')
 try: installed=m.version(name)
 except m.PackageNotFoundError:installed=None
 if installed!=version:print(row)
PY
)
if (("${#missing[@]}")); then
  timeout -k 5 120 "$py" -m pip install --disable-pip-version-check --no-cache-dir --target "$tmp/deps" "${missing[@]}"
fi
remaining=$((end-$(date +%s)))
(( remaining > 30 ))
timeout -s TERM -k 10 "$remaining" "$py" -B "$tmp/validation_pilot.py" "$tmp/base" "$training" \
 "$training/stage-vx-formal/STAGE_X_FREEZE.json" "$out" "$end"
timeout -s TERM -k 10 70 "$py" -B "$tmp/validation_pilot.py" "$tmp/base" "$training" \
 "$training/stage-vx-formal/STAGE_X_FREEZE.json" "$out" "$end"
