"""Retry only invalid B2 cells, verify the full selection, then run locked evaluation."""
from collections import Counter,defaultdict
from pathlib import Path
from time import time,sleep
import json,os,subprocess,sys
import numpy as np

from phase_ii.common import PROTOCOL,atomic_json,file_digest,population
from phase_ii.line_b.search import LIMIT
from fair_arm import bound_rotvec
from fair_curves import horizon
from b12_recovery import capacity as b12_capacity, prepare as b12_prepare, summarize as b12_summary
from b_trace_analysis import run as trace_analysis
from b_final_curves import build as resource_curves

root=Path(sys.argv[1]);deadline=int(sys.argv[2])
previous=root.parent/'ocamo-formal-b-1796096364'
anchor=root.parent/'ocamo-formal-b-1796069780'
dev=population('train')+population('validation')
cpus=sorted(os.sched_getaffinity(0))
hardware=os.environ['OCAMO_B_HARDWARE']
retained_cpu5c=root.parent/'ocamo-phase-ii-closure-b-1796131798'
alternate=os.environ['OCAMO_B_ALTERNATE']=='1'
status={'hardware':hardware,'alternate_hardware':alternate,
        'scope':'B development selection never reads A Test'}

def read(path):return json.loads(path.read_bytes())
def admitted():return time()+75<deadline and not (root/'BUDGET_STOP').exists()
def output(folder,source,track,i,arm,alpha):
    key='original-matched' if alpha is None else f'alpha-{alpha:g}'
    path=folder/source/track.partition/f'{i:03}'/f'{arm}-{key}'/'checkpoint.json'
    if path.exists():
        state=read(path)['state']
        if state['status']=='accepted':return state['output']
    return None
def save_status():
    atomic_json(root/'B_FINAL_QUEUE_STATUS.json',status)
    lines=['# OCaMo Phase II B 运行与科研回执','',
           f"硬件 {hardware}。A Test 未进入 B 选择。",'',
           f"状态 {status.get('state','executing')}。",'']
    if (root/'B2_PRETEST_FREEZE.json').is_file():
        chosen=read(root/'B2_PRETEST_FREEZE.json')
        lines.extend([f"Validation 冻结策略为 `{chosen['selected']}`。",""])
    for name,row in status.items():
        if isinstance(row,dict) and 'counts' in row:
            lines.append(f"- {name} 已验收 {row['counts'].get('accepted',0)}/{row['expected']}。")
    lines.extend(['','完整资源、逐策略统计、失败与 B12 见当前目录 JSON 和图表。'])
    pending=root/'B_SCIENTIFIC_RUN_REPORT.md.partial'
    pending.write_text('\n'.join(lines)+'\n')
    pending.replace(root/'B_SCIENTIFIC_RUN_REPORT.md')
def run(stage,matrix,expected,cases=None,test=False):
    plan=dict(phase=stage,matrix=matrix)
    if cases is not None:plan['cases']=sorted(cases)
    if test:plan['partition']='test'
    p=root/f'B_FINAL_PLAN_{stage}.json'
    if p.exists() and read(p)!=plan:
        raise ValueError('would rewrite frozen comparison plan')
    atomic_json(p,plan)
    if stage=='test' and read(root/'B2_PRETEST_FREEZE.json')['test_plan_sha256']!=file_digest(p):
        raise ValueError('Test plan differs from freeze')
    start=time()
    procs=[]
    for i in (0,1):
        if not admitted():break
        with (root/f'B-{stage}-{i}.log').open('a') as log:
            procs.append(subprocess.Popen(['taskset','-c',str(cpus[i]),'timeout','--kill-after=10',
               str(max(1,int(deadline-time()-35))),sys.executable,'-B',str(root/'fair_replay.py'),
               str(root),str(deadline),str(i),str(p)],stdout=log,stderr=log))
    progress=[root/f'B_FAIR_{stage}_PROGRESS_{i}.json' for i in (0,1)]
    while any(w.poll() is None for w in procs):
        for i,w in enumerate(procs):
            if w.poll() is not None:continue
            last=progress[i].stat().st_mtime if progress[i].exists() else start
            if not admitted() or time()-last>420:w.terminate()
        sleep(5)
    receipts={k:v for f in progress if f.exists() for k,v in read(f).items()}
    counts=Counter(v['status'] for v in receipts.values())
    status[stage]=dict(expected=expected,counts=dict(counts),elapsed=time()-start,exit_codes=[p.wait() for p in procs],
      failure_examples={k:v for k,v in receipts.items() if v['status']!='accepted'})
    save_status()
    return counts['accepted']==expected

# Verify that exact legal values are unchanged, round-off canonicalizes before scoring/publication,
# and a meaningful escape remains a hard failure. No earlier receipt is overwritten.
legal=np.array([LIMIT,-LIMIT,0.])
fixed,delta=bound_rotvec(legal)
np.testing.assert_array_equal(legal,fixed);assert delta==0.
repaired,delta=bound_rotvec(np.nextafter(legal,np.array([np.inf,-np.inf,0.])))
np.testing.assert_array_equal(legal,repaired);assert delta>0.
try:bound_rotvec([LIMIT+.00001,0,0])
except ValueError:pass
else:raise ValueError('frozen rotation domain broadened')
old=read(previous/'B2_FAIR_QUEUE_STATUS.json')
assert old['local']['counts']=={'accepted':648} and old['broad']['counts']=={'accepted':324}
# Earlier observed-work diagnosis and numerical-only traces are durable and sufficient;
# no measurements from A Test are read by either selection or this study.
atomic_json(root/'B_CLOSURE_HARDWARE.json',dict(config=hardware,alternate=alternate,pinned_workers=2,
 device_environment='fixed CPU product, isolated one thread per replay, two parallel workers',
 outputs_from_prior_role='historical hardware evidence, excluded from absolute alternate-device comparisons'))
failed=set()
for i in (0,1):
    for k,r in read(previous/f'B_FAIR_combo_PROGRESS_{i}.json').items():
        if r['status']!='accepted':
            assert 'outside frozen native rotvec cube' in r['error']
            failed.add(k)
assert len(failed)==4
matrix=[dict(alpha=.5,arms=sorted({k.split('/')[2] for k in failed}))]
old_domain=read(retained_cpu5c/'B2_DOMAIN_REPAIR.json')
assert set(old_domain['cases'])==failed
passed=True
status['repair']=dict(retained_cpu5c=4,source=str(retained_cpu5c/'B2_DOMAIN_REPAIR.json'),
                      repetition='none; replacement hardware has separate Validation controls')
save_status()
if not passed:
    status['state']='blocked by real-domain retry failure'
    save_status()
    raise SystemExit(0)
atomic_json(root/'B2_DOMAIN_REPAIR.json',dict(old_domain,
   provenance='original failures and accepted four CPU5C repair cases retained; no duplicate retest'))
def rank(arms,source):
    scores=[]
    for arm in arms:
        by=[]
        for i,t in enumerate(dev):
            if t.partition!='validation':continue
            row=None
            if source=='line-b-fair':row=output(root,source,t,i,arm,.5)
            if row is None and not (alternate and source=='line-b-fair'):
                row=output(previous,source,t,i,arm,.5)
            if row is None:raise ValueError(f'missing Validation receipt {t.scene}/{t.camera}/{arm}')
            event=row['stable_calibration']['0.5']; h=horizon(row)
            by.append((event is not None,min(event['output_time'],h) if event else h,
                        row['final_so3_error'] if row['final_so3_error'] is not None else 180.))
        a,b,c=np.asarray(by).T
        scores.append(dict(arm=arm,r=float(a.mean()),time=float(b.mean()),median_error=float(np.median(c)),tracks=len(a)))
    return sorted(scores,key=lambda x:(-x['r'],x['time'],x['median_error'],arms.index(x['arm'])))
original_plan=read(previous/'B_FAIR_PLAN_combo.json')
combos=original_plan['matrix'][0]['arms']
locals=['current--BOBYQA','current--AnalyticalTrust']
if alternate:
    # Re-establish the same already specified Validation cells on the alternate device.
    # The accepted historical tracks retain their original hardware, and neither Train
    # results nor additional methods are required for reopening the selection.
    rebase=['current--SchaulFixed','current--Schaul','prefix--Schaul',*locals,*combos]
    cases={f'{t.partition}/{i}/{arm}/alpha-0.5' for i,t in enumerate(dev) if t.partition=='validation' for arm in rebase}
    if not run('hardware_rebase',[dict(alpha=.5,arms=rebase)],len(cases),cases):
        status['state']='alternate-device Validation gate incomplete'
        save_status()
        raise SystemExit(0)
freeze_path=root/'B2_PRETEST_FREEZE.json'
if freeze_path.exists():
    freeze=read(freeze_path)
    test_path=root/'B_FINAL_PLAN_test.json'
    assert file_digest(test_path)==freeze['test_plan_sha256']
    assert freeze['hardware']==hardware and freeze['alternate_hardware']==alternate
    for name,sha in freeze['code_sha256'].items():
        assert file_digest(root/name)==sha
    test_matrix=read(test_path)['matrix']
    methods=freeze['methods'];test_methods=freeze['test_methods'];ratios=tuple(freeze['alphas'])
else:
    ranking=rank(combos,'line-b-fair')
    best_combination=ranking[0]['arm']
    local_ranking=rank(locals,'line-b-fair')
    combined=sorted([*local_ranking,*ranking], key=lambda x:(-x['r'],x['time'],x['median_error'],
                                      [*locals,*combos].index(x['arm'])))
    winner=combined[0]['arm']
    earlier=retained_cpu5c/'B2_PRETEST_FREEZE.json'
    if earlier.is_file():
        prior=read(earlier)
        assert prior['population_sha256']==file_digest(PROTOCOL/'population.json')
        assert file_digest(retained_cpu5c/'B_FINAL_PLAN_test.json')==prior['test_plan_sha256']
        winner=prior['selected']
    winning_local=winner if winner in locals else '--'.join(winner.split('--')[:2])
    best_combination=winner if winner in combos else next(x['arm'] for x in ranking if x['arm'].startswith(winning_local+'--'))
    methods=['current--Schaul','prefix--Schaul',winning_local,winning_local.replace('current','prefix',1),best_combination]
    test_methods=['current--SchaulFixed',*methods]
    ratios=(.1,.25,.5,1.)
    test_matrix=[dict(alpha=a,arms=test_methods) for a in ratios]
    test_path=root/'B_FINAL_PLAN_test.json'
    atomic_json(test_path,dict(phase='test',matrix=test_matrix,partition='test'))
    freeze=dict(population_sha256=file_digest(PROTOCOL/'population.json'),test_tracks=108,
       test_plan_sha256=file_digest(test_path),selection_split='Validation only',selection_alpha=.5,
       broad_rank=rank(['DIRECT','Grid','RegionBounded'],'line-b-search'),
       broad_selection_suite='pre-existing, fixed scope; not a timing comparison with replacement hardware',
       local_rank=local_ranking,combination_rank=ranking,selected=winner,best_combination=best_combination,combined_rank=combined,methods=methods,
       test_methods=test_methods,alphas=ratios,hardware=hardware,alternate_hardware=alternate,
       original_system_reference_sha256=file_digest(previous/'B2_SYSTEM_REFERENCE.json'),
       selection_order=['stable 0.5 degree recovery fraction','restricted mean recovery time','median final error','original plan order'],
       code_sha256={x:file_digest(root/x) for x in ('fair_arm.py','fair_replay.py','observation_sgd.py','frozen_search_wall.py','native_bounds.py')},
       oracle='frozen privileged row 6 objective; historical full original OCaMo system separate',
       analysis_blinding='No Line A Test artifacts are input to B selection',
       retained_cpu5c_decision_sha256=file_digest(earlier) if earlier.is_file() else None)
    freeze_path=root/'B2_PRETEST_FREEZE.json'
    if freeze_path.is_file() and read(freeze_path)!=json.loads(json.dumps(freeze)):
        raise ValueError('immutable B2 freeze changed')
    atomic_json(freeze_path,freeze)
if not admitted():
    raise SystemExit('no lease for B2')
dev_ratios=ratios if alternate else (.1,.25,1.)
cross=run('ratios',[dict(alpha=a,arms=methods) for a in dev_ratios],len(dev)*len(methods)*len(dev_ratios))
resource_curves(root,previous,'ratios')
if not cross:
    status['state']='B2 development resource ratios incomplete'
    save_status()
    raise SystemExit(0)
full=run('test',test_matrix,108*len(test_methods)*len(ratios),test=True)
resource_curves(root,previous,'test')
if not full:
    status['state']='full B2 Test incomplete'
    save_status()
    raise SystemExit(0)
status['state']='B2_COMPLETE'
save_status()
if admitted():
    more=subprocess.run([sys.executable,'-B',str(root/'b2_test_curves.py'),str(root),str(deadline)],check=False)
    status['curve_abg_returncode']=more.returncode
    save_status()
matrix,case_set=b12_prepare(root,previous,freeze)
if b12_capacity(root,deadline,len(case_set)):
    b12_full=run('b12',matrix,len(case_set),case_set)
    b12_summary(root,freeze)
    status['state']='CLOSED_B2_AND_50_PERCENT_B12' if b12_full else 'B2_COMPLETE_B12_PARTIAL'
else:
    status['state']='B2_COMPLETE_B12_NOT_ADMITTED_BY_BUDGET_OR_LEASE'
save_status()
