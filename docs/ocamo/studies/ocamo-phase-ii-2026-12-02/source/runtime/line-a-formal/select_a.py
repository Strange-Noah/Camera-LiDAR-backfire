from pathlib import Path
import json,sys
import torch
from phase_ii.common import atomic_json,file_digest,PROTOCOL
root=Path(sys.argv[1]);line=root/'line-a'
groups={'M':['DEV-M-hard','DEV-M-soft01','DEV-M-soft001'],'C':['DEV-C-mu1','DEV-C-mu10']}
selection={}
for target,variants in groups.items():
    rows=[]
    for name in variants:
        path=line/(name+'.pt')
        rc=json.loads((line/(name+'.exit.json')).read_text())['exit_code']
        if rc: raise RuntimeError(f'development cell failed: {name}')
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        if len(checkpoint['history'])!=30:raise RuntimeError(f'only partial epochs: {name}')
        rows.append(dict(id=name,path=path.as_posix(),checkpoint_sha256=file_digest(path),
                         validation_score=checkpoint['best']))
    winner=max(rows,key=lambda q:tuple(q['validation_score']))
    selection[target]=dict(winner,alternatives=rows)
atomic_json(root/'A_DEVELOPMENT_SELECTION.json',dict(selection,
            population=file_digest(PROTOCOL/'population.json'),partition='validation',
            ranking='frozen Validation comparison tuple'))
