from collections import Counter,defaultdict
from pathlib import Path
from time import time,sleep
import json,os,subprocess,sys
import numpy as np
import torch
from phase_ii.common import PROTOCOL,atomic_json,file_digest,population
from phase_ii.line_a.evaluation import paired_scenes

root=Path(sys.argv[1]);end=int(sys.argv[2]);origin=root.parent/'ocamo-formal-a-1796069896'
torch.set_num_threads(1)
def durable(name):
 return json.loads((origin/name).read_bytes())
frozen=root.parent/'ocamo-phase-ii-final-a-1796128525'
a4=durable('A4_VALIDATION_GATE_EVIDENCE.json');core=durable('A3_CORE_SELECTION.json')
old_freeze=json.loads((frozen/'A_PRETEST_FREEZE.json').read_bytes())
gate=json.loads((frozen/'A5_GATE_DECISION.json').read_bytes())
validated=json.loads((frozen/'A_EVAL_validation_STATUS.json').read_bytes())
assert not gate['trigger'] and validated['accepted']==24 and old_freeze['test_tracks']==108
assert old_freeze['selected_A4']=={'baseline':'baseline/T20','selected':'selected/T40'}
copy=frozen/'A_MODEL_INVENTORY.json'
assert file_digest(copy)==old_freeze['inventory_sha256']
target=root/'A_MODEL_INVENTORY.json'
if not target.exists():target.write_bytes(copy.read_bytes())
assert file_digest(target)==old_freeze['inventory_sha256']
assert len(json.loads(target.read_bytes())['checkpoints'])==31
assert old_freeze['population_sha256']==file_digest(PROTOCOL/'population.json')
root.chmod(0o700)
atomic_json(root/'A_PRETEST_FREEZE.json',dict(old_freeze,
      access_policy='A_TEST_SEALED_INDEPENDENTLY',prior_freeze_sha256=file_digest(frozen/'A_PRETEST_FREEZE.json'),
      validation_receipt_sha256=file_digest(frozen/'A_validation_SCIENTIFIC_COMPARISONS.json'),
      scoring_source_sha256=file_digest(root/'a_evaluate.py'),
      confidentiality='A Test is isolated and never read by B selection'))
def admit():
 return time()+150<end and not (root/'BUDGET_STOP').exists()
def execute(split):
 started=time()
 cpus=sorted(os.sched_getaffinity(0))
 workers=[]
 for i in range(int(os.environ.get('OCAMO_A_WORKERS','2'))):
    log=(root/f'A-{split}-{i}.log').open('a')
    worker=subprocess.Popen(['taskset','-c',str(cpus[i]),'timeout','--kill-after=10',
         str(max(1,int(end-time()-30))),sys.executable,'-B',str(root/'a_evaluate.py'),
         str(root),str(end),split,str(i)],stdout=log,stderr=log)
    log.close()
    workers.append(worker)
 while any(w.poll() is None for w in workers):
    for i,w in enumerate(workers):
        if w.poll() is not None:continue
        f=root/f'A_EVAL_{split}_{i}.json'
        last=f.stat().st_mtime if f.exists() else started
        if not admit() or time()-last>570:w.terminate()
    sleep(6)
 rows=[]
 for file in sorted((root/'a-evaluation'/split).glob('*/checkpoint.json')):
    state=json.loads(file.read_bytes())['state']
    if state['status']=='accepted':rows.append(state['output'])
 required=len(population(split))
 atomic_json(root/f'A_EVAL_{split}_STATUS.json',dict(accepted=len(rows),required=required,
      elapsed=time()-started,exit_codes=[w.returncode for w in workers]))
 return rows,required
metric=lambda response,key:lambda r:r[response]['T40'][key]
keys={'signed_T40':metric('construction','correct'),'margin_p05_T40':metric('construction','low'),
 'odd_T40':metric('held_out','odd_error'),'even_T40':metric('held_out','even_error'),
 'response_error_T40':metric('held_out','response_error'),'held_out_signed_T40':metric('held_out','correct'),
 'bank_so3_deg':lambda r:r['bank']['so3_degrees'],'final_online_so3_deg':lambda r:r['online']['final_so3_deg']}
winner=lambda label:Path(a4['cells'][label]['artifact']).stem
def analysis(rows,split):
 if not rows:return {}
 labels=sorted(rows[0]['results']); by_label={}
 for label in labels:
    scenes=defaultdict(list)
    for t in rows:scenes[t['identity']['scene']].append(t['results'][label])
    by_label[label]=scenes
 aggregate={label:{k:dict(mean=float(np.mean([f(t['results'][label]) for t in rows])),
     median=float(np.median([f(t['results'][label]) for t in rows]))) for k,f in keys.items()} for label in labels}
 diffs={}
 def paired(first,second,group):
    if first not in by_label or second not in by_label:return
    diffs[first+' minus '+second]=dict(group=group,metrics={k:paired_scenes(by_label[first],by_label[second],f)
     for k,f in keys.items()})
 for v in ('X0','Xnew'):
    cells={x['loss']:Path(x['artifact']).stem for x in core['cells'] if x['descriptor']==v}
    for loss in ('R','M','C'):paired(cells[loss],cells['G0'],'loss fixed descriptor')
 for loss in ('G0','R','M','C'):
    cells={x['descriptor']:Path(x['artifact']).stem for x in core['cells'] if x['loss']==loss}
    paired(cells['Xnew'],cells['X0'],'descriptor fixed loss')
 for module in ('XS','XJ','XV'):
    paired('A-R-Xnew','module-Xnew-'+module,'drop one module fixed capacity')
 paired('A-R-Xnew','module-X0-matched','capacity-matched descriptor')
 for role in ('baseline','selected'):
    for schedule in ('T5','T10','T20','T40','Tmulti','Tmix'):
       paired(winner(role+'/'+schedule),winner(role+'/T1'),'window fixed loss and descriptor')
    for seed in (20261128,20261129):
       paired(f'seed-{role}-{seed}',winner(role+'/Tmix'),'seed fixed configuration')
 atomic_json(root/f'A_{split}_SCIENTIFIC_COMPARISONS.json',dict(split=split,tracks=len(rows),
      scenes=len({r['identity']['scene'] for r in rows}),models=aggregate,paired=diffs,
      primary='equal track-weighted fraction across signed T40 probes above frozen response selection tolerance',
      paired_unit='scene clusters; 2000 bootstrap draws'))
 return diffs
test,n=execute('test')
analysis(test,'test')
if len(test)!=108:
    raise SystemExit('A Test partial; retain checkpoint and resume same root')
import tarfile
paths=sorted((root/'a-evaluation'/'test').glob('*/checkpoint.json'))
assert len(paths)==108
archive=root/'A_TEST_SEALED_RESULTS.tar.gz'
tmp=archive.with_suffix('.tmp')
with tarfile.open(tmp,'w:gz') as out:
    for path in [root/'A_PRETEST_FREEZE.json',root/'A_TEST_STATUS.json' if (root/'A_TEST_STATUS.json').exists()
                 else root/'A_EVAL_test_STATUS.json',root/'A_test_SCIENTIFIC_COMPARISONS.json',*paths]:
        out.add(path,arcname=str(path.relative_to(root)),recursive=False)
tmp.replace(archive); archive.chmod(0o600)
atomic_json(root/'A_CLOSURE.json',dict(status='TEST_COMPLETE_INDEPENDENTLY_SEALED',test_tracks=108,
      selection='Validation only',sealed_artifact=archive.name,sha256=file_digest(archive),
      restriction='No use of A Test in B development, ranking, or strategy selection'))
