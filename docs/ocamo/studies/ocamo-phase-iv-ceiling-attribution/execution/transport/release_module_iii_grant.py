from pathlib import Path
import json
import subprocess
import sys

folder = Path(sys.argv[1])
batch = json.loads((folder / 'public.json').read_bytes())
assert batch['module'] == 'MODULE_III'
notebook = batch['notebook']
assert notebook in {'mathewzhou/ocamo-phase-iv-formal-module-iii' + s for s in ('', '-lane-2', '-lane-3', '-lane-4')}
if (folder / 'released.json').exists():
    sys.exit(0)

rows = json.loads((folder / 'readback.json').read_bytes())
tracks = [row['track'] for row in batch['tracks']]
assert set(tracks) == {row['track'] for row in rows if row['status'] == 'INDEPENDENT_READBACK_COMPLETE'}
status = subprocess.check_output(['kaggle', '-W', 'kernels', 'status', notebook], text=True)
assert 'KernelWorkerStatus.COMPLETE' in status
dataset = batch['dataset']
assert dataset == 'mathewzhou/' + batch['id'] + '-grant'
assert batch['id'].startswith('ocamo-iv-iii-group-')
subprocess.run(['kaggle', '-W', 'datasets', 'delete', '-y', dataset], check=True)
receipt = {'module':'III', 'tracks':tracks, 'provider':'COMPLETE',
           'temporary_dataset_deleted':True, 'dataset':dataset}
(folder / 'released.json').write_text(json.dumps(receipt) + '\n')
for name in ('grant/ocamo-grants.json', 'grant-readback/ocamo-grants.json', 'grant-readback/ocamo-grants.json.zip'):
    (folder / name).unlink(missing_ok=True)
