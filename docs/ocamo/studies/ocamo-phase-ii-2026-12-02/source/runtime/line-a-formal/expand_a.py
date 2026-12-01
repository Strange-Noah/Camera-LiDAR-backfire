"""Schedule frozen A3 controls and A4, using only the completed Validation cells."""
from pathlib import Path
from time import sleep, time
import json,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
import torch
from phase_ii.common import atomic_json,PROTOCOL,file_digest

root=Path(sys.argv[1]); deadline=int(sys.argv[2]);line=root/'line-a'
base='/tmp/ocamo-phase-ii-rc1/base'
archive='/workspace/project-archives/2026-11-27-cloud-migration-v1'
decision=json.loads((root/'A_DEVELOPMENT_SELECTION.json').read_text())
conditions={'G0':('A-G0-Xnew',[]),'R':('A-R-Xnew',[])}
conditions['M']=(decision['M']['id'],{'DEV-M-hard':[],'DEV-M-soft01':['--tau','.1'],
                       'DEV-M-soft001':['--tau','.01']}[decision['M']['id']])
conditions['C']=(decision['C']['id'],{'DEV-C-mu1':['--mu','1'],'DEV-C-mu10':['--mu','10']}[decision['C']['id']])
ranked=[]
for loss,(name,options) in conditions.items():
    for desc in ('X0','Xnew'):
        candidate=line/(name+'.pt' if desc=='Xnew' else f'A-{loss}-X0.pt')
        ck=torch.load(candidate,weights_only=True,map_location='cpu')
        if len(ck['history'])!=30:raise RuntimeError(f'partial A3 {candidate.name}')
        ranked.append(dict(loss=loss,descriptor=desc,options=options,validation=ck['best'],
                           artifact=candidate.as_posix(),sha256=file_digest(candidate)))
selected=max((x for x in ranked if x['loss']!='G0'),key=lambda x:tuple(x['validation']))
control=next(x for x in ranked if x['loss']=='G0' and x['descriptor']==selected['descriptor'])
atomic_json(root/'A3_CORE_SELECTION.json',dict(population=file_digest(PROTOCOL/'population.json'),
    split='validation',selected=selected,control=control,cells=ranked))
def admit():return not (root/'BUDGET_STOP').exists() and time()+120<deadline
def execute(spec):
    if not admit():return 'not_admitted'
    stage,name,loss,descriptor,args=spec
    filepath=line/f'{name}.json'
    config=[sys.executable,'-B','-m','phase_ii.line_a.cloud',stage,'--checkout',base,'--archive',archive,
            '--execute','--cpu-threads','1','--loss',loss,'--descriptor',descriptor,'--epoch-budget','30',
            '--output',str(filepath),*args]
    prior=filepath.with_suffix('.exit.json')
    ckpt=filepath.with_suffix('.pt')
    if filepath.exists() and prior.exists() and json.loads(prior.read_bytes()).get('exit_code')==0 and ckpt.exists():
        state=torch.load(ckpt,map_location='cpu',weights_only=True)
        if len(state['history'])==30:
            return 'accepted_reused'
    with filepath.with_suffix('.log').open('a') as log:
        proc=subprocess.Popen(config,stdout=log,stderr=log)
        last_progress=time()
        last_commit=ckpt.stat().st_mtime_ns if ckpt.exists() else None
        reason=None
        while proc.poll() is None:
            stamp=ckpt.stat().st_mtime_ns if ckpt.exists() else None
            if stamp!=last_commit:
                last_commit=stamp
                last_progress=time()
            if not admit() or time()-last_progress>900:
                reason='workload limit' if not admit() else 'no new epoch checkpoint for 900 seconds'
                proc.terminate()
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                break
            sleep(8)
        code=proc.returncode
    atomic_json(prior,dict(exit_code=code,stop_reason=reason))
    return code

suite=[]
for descriptor in ('X0-matched','Xnew-XS','Xnew-XJ','Xnew-XV'):
    suite.append(('A3','module-'+descriptor,selected['loss'],descriptor,selected['options']))
for case in ('selected','baseline'):
    ref=selected if case=='selected' else control
    for seed in ('20261128','20261129'):
        suite.append(('A3',f'seed-{case}-{seed}',ref['loss'],ref['descriptor'],ref['options']+['--seed',seed]))
for case,ref in [('selected',selected),('baseline',control)]:
    for schedule in ('T1','T5','T10','T20','T40','Tmulti','Tmix'):
        # Tmix is exactly the previously accepted A3 scientific job.
        if schedule=='Tmix':continue
        suite.append(('A4',f'A4-{case}-{schedule}',ref['loss'],ref['descriptor'],ref['options']+['--schedule',schedule]))
pending={}
with ThreadPoolExecutor(max_workers=2) as pool:
    for i in range(0,len(suite),2):
        if not admit():break
        submitted=suite[i:i+2]
        for spec, result in zip(submitted,pool.map(execute,submitted),strict=True):
            pending[spec[1]]=result
        atomic_json(root/'A_CONTROLS_A4.json',dict(results=pending,planned=len(suite),
            A5='awaits frozen Validation history gate',Test='awaits frozen Validation selection receipt'))

a4={}
for role,ref in [('selected',selected),('baseline',control)]:
    for schedule in ('T1','T5','T10','T20','T40','Tmulti','Tmix'):
        name=f'A4-{role}-{schedule}' if schedule!='Tmix' else f"A-{ref['loss']}-{ref['descriptor']}"
        checkpoint=line/(name+'.pt') if schedule!='Tmix' else Path(ref['artifact'])
        if not checkpoint.exists(): continue
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if len(state['history'])==30:
            a4[role+'/'+schedule]=dict(artifact=str(checkpoint),sha256=file_digest(checkpoint),
                                      validation=state['best'])
atomic_json(root/'A4_VALIDATION_GATE_EVIDENCE.json',dict(stage='A4',partition='validation',
    population_sha256=file_digest(PROTOCOL/'population.json'),cells=a4,expected=14,
    status='ready_for_history_and_test_selection' if len(a4)==14 else 'partial',
    scope='raw frozen Validation selection metrics and checkpoint hashes'))
