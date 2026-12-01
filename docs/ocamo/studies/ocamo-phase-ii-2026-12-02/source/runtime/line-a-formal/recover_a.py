import json
import os
import sys
from pathlib import Path
import torch
from phase_ii.common import atomic_json, file_digest

root = Path(sys.argv[1])
run = sys.argv[2]
snap = {}
minimum = {'A-G0-X0': 17, 'A-R-X0': 1}
for path in sorted((root/'line-a').glob('*.pt')):
    ckpt = torch.load(path, weights_only=True, map_location='cpu')
    required = {'identity', 'history', 'model', 'optimizer', 'multipliers', 'best_state'}
    if not required <= ckpt.keys():
        raise ValueError(f'invalid checkpoint keys in {path.name}')
    history = ckpt['history']
    if not minimum.get(path.stem, 0) <= len(history) <= 30:
        raise ValueError(f'unexpected history length in {path.name}')
    snap[path.stem] = dict(epochs=len(history), sha256=file_digest(path),
                           history_wall_seconds=[x.get('wall_seconds') for x in history])
if not minimum.keys() <= snap.keys():
    raise ValueError('previously verified A checkpoints missing')
atomic_json(root/f'A_RECOVERY_{run}.json', dict(checkpoints=snap,
             verified='full checkpoint readback before resuming optimizer'))
old = root.parent.parent/'a-numerical'/'development'
rows = {}
for artifact in sorted(old.glob('*/*/checkpoint.json')):
    state = json.loads(artifact.read_bytes())['state']
    certificate = state.get('output',{}).get('M') or {}
    if certificate.get('status') == 'ACCEPTED':
        identity = '-'.join((artifact.parent.parent.name, artifact.parent.name))
        rows[identity] = dict(source=str(artifact), sha256=file_digest(artifact), certificate=certificate)
for artifact in sorted((root/'a-numerical').glob('*[0-9]/checkpoint.json')):
    state = json.loads(artifact.read_bytes())['state']
    certificate = state.get('output',{}).get('result') or {}
    if certificate.get('status') == 'ACCEPTED':
        identity = artifact.parent.name
        if identity in rows:
            raise ValueError('duplicate M certificate '+identity)
        rows[identity] = dict(source=str(artifact), sha256=file_digest(artifact), certificate=certificate)
atomic_json(root/f'A_M_CERTIFICATES_{run}.json', dict(count=len(rows), expected=528, by_window=rows,
             status='FROZEN' if len(rows)==528 else 'REQUIRES_RECONCILIATION'))
print(json.dumps(dict(checkpoints={k:v['epochs'] for k,v in snap.items()}, M_certificates=len(rows))),flush=True)
