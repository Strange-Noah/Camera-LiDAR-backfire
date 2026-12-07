set -eu
w=$1
ds=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["dataset"])' "$w/public.json")
kaggle -W datasets create -q -p "$w/grant" > "$w/create.log" 2>&1 || { tail -5 "$w/create.log"; exit 1; }
for n in $(seq 1 12); do
 if kaggle -W datasets download "$ds" -f ocamo-grants.json -p "$w/grant-readback" --force > "$w/download.log" 2>&1; then
  if [ -f "$w/grant-readback/ocamo-grants.json" ]; then break; fi
  if [ -f "$w/grant-readback/ocamo-grants.json.zip" ]; then unzip -oq "$w/grant-readback/ocamo-grants.json.zip" -d "$w/grant-readback"; break; fi
 fi
 sleep 3
done
cmp "$w/grant/ocamo-grants.json" "$w/grant-readback/ocamo-grants.json"
kaggle -W kernels push -p "$w/kernel" -t "${2:-600}"
