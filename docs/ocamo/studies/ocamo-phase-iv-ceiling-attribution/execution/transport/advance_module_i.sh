set -eu
root=$1
current=$2
shift 2
slug=mathewzhou/ocamo-phase-iv-formal-module-i-group
state=$(kaggle -W kernels status "$slug")
printf '%s\n' "$state"
case "$state" in *KernelWorkerStatus.COMPLETE*|*KernelWorkerStatus.ERROR*) ;; *) exit 10 ;; esac
python_exec=${OCAMO_PYTHON:-/Library/Frameworks/Python.framework/Versions/3.13/bin/python3}
"$python_exec" "$root/group_collect.py" "$current"
python3 - "$current" "$@" <<'PY'
from pathlib import Path
import sys,json
folder=Path(sys.argv[1])
given=[int(x) for x in sys.argv[2:]]
status=json.loads((folder/'readback.json').read_bytes())
assert all(x['status']=='INDEPENDENT_READBACK_COMPLETE' for x in status),status
assert given==list(range(max(x['track'] for x in status)+1,max(x['track'] for x in status)+1+len(given)))
PY
dataset=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["dataset"])' "$current/public.json")
case "$dataset" in mathewzhou/ocamo-iv-group-*-grant) ;; *) exit 2 ;; esac
if [ ! -f "$current/released.json" ]; then kaggle -W datasets delete -y "$dataset"; fi
"$python_exec" - "$current" "$dataset" <<'PY_RELEASE'
from pathlib import Path
import json,sys
folder=Path(sys.argv[1])
tracks=[item['track'] for item in json.loads((folder/'public.json').read_bytes())['tracks']]
(folder/'released.json').write_text(json.dumps(dict(module='I',tracks=tracks,provider='COMPLETE',temporary_dataset_deleted=True,dataset=sys.argv[2])))
PY_RELEASE
rm -f "$current/grant/ocamo-grants.json" "$current/grant-readback/ocamo-grants.json" "$current/grant-readback/ocamo-grants.json.zip"
next=${OCAMO_PREPARED_MODULE_I:-}
if [ -n "$next" ]; then
  if ! "$python_exec" - "$next" "$@" <<'PY_CHECK'
from pathlib import Path
import json,sys,time
path=Path(sys.argv[1])
pub=json.loads((path/'public.json').read_bytes())
assert [row['track'] for row in pub['tracks']]==[int(x) for x in sys.argv[2:]]
assert pub['expiry']-time.time()>5400
assert (path/'grant/ocamo-grants.json').is_file()
PY_CHECK
  then next=
  fi
fi
if [ -z "$next" ]; then
  next=$("$python_exec" "$root/group_prepare.py" "$@")
fi
submit="$root/submit.sh"
if [ ! -f "$submit" ]; then submit=/private/tmp/ocamo-batch.TLjszm/submit.sh; fi
bash "$submit" "$next" 5100
