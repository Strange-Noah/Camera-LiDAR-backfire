set -eu
current=$1
lane=$2
shift 2
base=$(cd "$(dirname "$0")" && pwd)
py=${OCAMO_PYTHON:-/Library/Frameworks/Python.framework/Versions/3.13/bin/python3}
slug=mathewzhou/ocamo-phase-iv-formal-module-ii
case "$lane" in primary) ;; 2) slug="$slug-lane-2";; *) exit 3;; esac
state=$(kaggle -W kernels status "$slug")
case "$state" in *KernelWorkerStatus.COMPLETE*) ;; *) printf '%s\n' "$state"; exit 10;; esac
ds=$("$py" - "$current" "$slug" "$@" <<'PY'
import json,sys
from pathlib import Path
folder=Path(sys.argv[1])
q=json.loads((folder/'public.json').read_bytes())
r=json.loads((folder/'readback.json').read_bytes())
old={j['track'] for j in q['tracks']}
new=set(map(int,sys.argv[3:]))
assert q['notebook']==sys.argv[2]
assert old=={x['track'] for x in r if x['status']=='INDEPENDENT_READBACK_COMPLETE'}
assert len(new)==len(sys.argv[3:]) and not old & new
print(q['dataset'])
PY
)
case "$ds" in mathewzhou/ocamo-iv-*-grant) ;; *) exit 4;; esac
if [ ! -f "$current/released.json" ]; then
  kaggle -W datasets delete -y "$ds"
  "$py" - "$current" "$ds" <<'PY'
import json,sys
from pathlib import Path
folder=Path(sys.argv[1])
q=json.loads((folder/'public.json').read_bytes())
(folder/'released.json').write_text(json.dumps(dict(module='II',tracks=[x['track'] for x in q['tracks']],provider='COMPLETE',temporary_dataset_deleted=True,dataset=sys.argv[2])))
for name in ('grant/ocamo-grants.json','grant-readback/ocamo-grants.json','grant-readback/ocamo-grants.json.zip'):
    (folder/name).unlink(missing_ok=True)
PY
fi
next=$(OCAMO_BATCH_LANE="$lane" "$py" "$base/group_ii_prepare.py" "$@")
submit="$base/submit.sh"
if [ ! -f "$submit" ]; then submit=/private/tmp/ocamo-batch.TLjszm/submit.sh; fi
bash "$submit" "$next" "$(($# * 2490 + 750))"
