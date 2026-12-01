set -euo pipefail
output=$1
deadline=$2
cd /tmp/ocamo-phase-ii-rc1
mkdir -p "$output"
exec > >(tee -a "$output/setup.log") 2>&1
printf '%s  %s\n' 3c92176ef2dda49317472e5028d60eea30e24e2838acaff1e970feb3a8d23618 phase-ii-v1.0-cloud-pilot-rc1.tar.gz | sha256sum -c -
tar --no-same-owner --no-same-permissions -xzf base.tar.gz
tar --no-same-owner --no-same-permissions -xzf phase-ii-v1.0-cloud-pilot-rc1.tar.gz
test "$(git -C base rev-parse HEAD)" = 1c8191b73eedd34561733a2536c5ff2b463bbba8
printf 'Runtime resources\n'
uname -a
nproc
free -b
python=/workspace/staging/ocamo/venv-cpu/bin/python
if [[ ! -x "$python" ]]; then python=$(command -v python3); fi
export PYTHONPATH="/tmp/ocamo-phase-ii-rc1/deps"
mapfile -t missing < <("$python" -B - Phase_II/requirements-cloud.txt <<'PY'
import importlib.metadata as m,sys
for row in open(sys.argv[1]):
    row=row.strip()
    if not row or row.startswith('#'):continue
    name,version=row.split('==')
    try: found=m.version(name)
    except m.PackageNotFoundError:found=None
    if found!=version:print(row)
PY
)
if (( ${#missing[@]} )); then
    printf 'Missing pinned packages: %s\n' "${missing[*]}"
    timeout --kill-after=3 420 "$python" -m pip install --disable-pip-version-check --no-cache-dir --target "$PYTHONPATH" "${missing[@]}"
fi
"$python" -B -m pip freeze >"$output/linux-environment-lock.txt" || true
"$python" -B - <<'PYENV'
import numpy, scipy, torch, pandas, pybobyqa, matplotlib
print('Linux imports', numpy.__version__,scipy.__version__,torch.__version__,pandas.__version__)
assert not torch.cuda.is_available()
PYENV
cd Phase_II
# pilot.sh deliberately defines its own PYTHONPATH. Wrap the interpreter so
# missing packages can be installed on the disposable disk without touching the shared venv.
cat > /tmp/ocamo-phase-ii-rc1/python-pilot <<EOF
#!/bin/bash
export PYTHONPATH="/tmp/ocamo-phase-ii-rc1/deps:\${PYTHONPATH:-}"
exec "$python" "\$@"
EOF
chmod +x /tmp/ocamo-phase-ii-rc1/python-pilot
export PYTHONPATH="$PWD:/tmp/ocamo-phase-ii-rc1/base"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=/tmp/ocamo-phase-ii-rc1/python-pilot
source="$(dirname "$output")"
mkdir -p /tmp/ocamo-v11-acceptance
cd "$source"
sha256sum -c phase-ii-efficiency-v11-candidate.sha256
tar --no-same-owner --no-same-permissions -xzf phase-ii-efficiency-v11-candidate.tar.gz -C /tmp/ocamo-v11-acceptance
cd /tmp/ocamo-v11-acceptance/Phase_II
export PYTHONPATH="$PWD:/tmp/ocamo-phase-ii-rc1/base"
export OCAMO_EXACT_TRAIN_CACHE=/tmp/ocamo-staged-exact-cache
archive=/workspace/project-archives/2026-11-27-cloud-migration-v1
"$py" -B -m phase_ii.deploy --checkout /tmp/ocamo-phase-ii-rc1/base --archive "$archive" > "$output/PREFLIGHT.json"
cp /tmp/ocamo-phase-ii-rc1/*.py "$output/"
export PYTHONPATH="$PWD:/tmp/ocamo-phase-ii-rc1/base:$output"
export OCAMO_A_WORKERS=1
exec "$py" -B "$output/final_queue.py" "$output" "$deadline"
