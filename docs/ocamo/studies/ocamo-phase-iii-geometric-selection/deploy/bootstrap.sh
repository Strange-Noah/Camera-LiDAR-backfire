#!/usr/bin/env bash
set -euo pipefail
root=$1
expected=$2
commit=$3
deadline=$4
stop_at=$5
role=$6
stage=$7
mkdir -p "$root"
chmod 700 "$root"
mountpoint -q /workspace
if [[ "$role" = quality ]]; then
   nohup setsid bash "$stage/source/deploy/safety.sh" "$root" "$expected" "$stop_at" quality      </dev/null >>"$root/remote-guard-quality.log" 2>&1 &
else
   test -s "$root/QUALITY_DONE.json"
   test -s "$root/PROVIDER_STOP_QUALIFIED.json"
   nohup setsid bash "$stage/source/deploy/safety.sh" "$root" "$expected" "$stop_at" formal      </dev/null >>"$root/remote-guard-formal.log" 2>&1 &
fi
guard=$!
for i in {1..12}; do
  [[ -f "$root/REMOTE_GUARD-$role.json" ]] && break
  kill -0 "$guard"
  sleep 1
done
test -s "$root/REMOTE_GUARD-$role.json"
exec >>"$root/bootstrap-$role.log" 2>&1
cd "$stage"
tar --no-same-owner --no-same-permissions -xzf base.tar.gz
test "$(git -C base rev-parse HEAD)" = 1c8191b73eedd34561733a2536c5ff2b463bbba8
formal=/workspace/results/phase-ii-formal/ocamo-phase-ii-formal-1796049877/efficiency-v11
(cd "$formal" && sha256sum --check phase-ii-efficiency-v11-candidate.sha256)
tar --no-same-owner --no-same-permissions -xzf "$formal/phase-ii-efficiency-v11-candidate.tar.gz"
python=/workspace/staging/ocamo/venv-cpu/bin/python
[[ -x "$python" ]] || python=$(command -v python3)
export PYTHONPATH="$stage/source:$stage/Phase_II:$stage/base:$stage/deps"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mapfile -t missing < <("$python" -B - "$stage/Phase_II/requirements-cloud.txt" <<'PY'
import importlib.metadata as m,sys
for line in open(sys.argv[1]):
 s=line.strip()
 if not s or s.startswith('#'):continue
 name,version=s.split('==')
 try: installed=m.version(name)
 except m.PackageNotFoundError:installed=None
 if version!=installed:print(s)
PY
)
if (( ${#missing[@]} )); then
  timeout -k 5 420 "$python" -m pip install --disable-pip-version-check --no-cache-dir --target "$stage/deps" "${missing[@]}"
fi
"$python" -m pip freeze > "$root/environment-$role.txt"
limit=$((deadline-$(date +%s)))
test "$limit" -gt 30
if [[ "$role" = quality ]]; then
  timeout -s TERM -k 20 "$limit" "$python" -B - "$root" "$stage/base" "$commit" "$deadline" <<'PY'
import sys
from pathlib import Path
from phase_iii.run import preflight, interruption, atomic_json
r,c=map(Path,sys.argv[1:3]); preflight(r,c,sys.argv[3]); interruption(r,c,int(sys.argv[4]))
atomic_json(r/"QUALITY_DONE.json",{"status":"ACCEPTED","real_parity":True,"real_restart":True})
PY
else
  rm -f "$root/BUDGET_STOP"
  timeout -s TERM -k 20 "$limit" "$python" -B -m phase_iii.run "$root" "$stage/base" "$commit" "$deadline" "$root/REMOTE_GUARD-formal.json"
fi
