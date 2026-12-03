"""Persist and publish completed supplement stages, then stop only this instance."""
import datetime,gzip,json,os,runpy,shlex,shutil,subprocess,sys,time
from pathlib import Path
here=Path.cwd()
top=here.parent
m=runpy.run_path(str(here/'lease.py'))
d=m['read']('delivery.json'); ssh=m['read']('ssh.json'); lease=m['read']('lease.json')
assert d['root']==lease['root'] and lease['name'].startswith('ocamo-recovery-b-')
assert m['read']('REMOTE_GUARD-formal.json')['status']=='ARMED'
api=m['api']; root=d['root']; pod=d['id']
assert api('GET','pods/'+pod)['name']==lease['name']
mount='/tmp/phase-iii-descriptor-runtime'
branch='repos/Strange-Noah/Camera-LiDAR-backfire/git/ref/heads/noah/ocamo-experiments'
rel=Path('docs/ocamo/studies/ocamo-phase-ii-2026-12-02/line-b-low-resource-supplement')
package=top/rel
package.mkdir(parents=True,exist_ok=True)
data=package/'results';data.mkdir(exist_ok=True)
stage_paths={
    'development-benchmark.jsonl.gz':('benchmark-DONE.json',108),
    'validation-supplement.jsonl.gz':('validation-DONE.json',480),
    'validation-feu.jsonl.gz':('feu-DONE.json',8),
    'historical-test-supplement.jsonl.gz':('test-DONE.json',2160),
    'validation-pilot.jsonl.gz':('PILOT_ADMISSION.json',40)}
def get(n):
    v=m['get_remote'](ssh,root,n,timeout=12)
    return json.loads(v) if v else None
def publish(names,label):
    parent=subprocess.check_output(['gh','api',branch,'--jq','.object.sha'],text=True,timeout=24).strip()
    args=[str(rel/'results'/n) for n in names]
    receipt=subprocess.check_output([sys.executable,str(top/'publish_large.py'),str(top),parent,label,*args],timeout=480)
    m['save'](f'github-acceptance-{int(time.time())}.json',json.loads(receipt))
def archive_file(n,count):
    path=data/n
    tmp=path.with_suffix('.partial')
    full=shlex.quote(root+'/'+n)
    try:
        with tmp.open('wb') as stream:
            proc=subprocess.run([*ssh,'ionice -c3 nice -n 15 cat '+full],stdout=stream,stderr=subprocess.PIPE,timeout=180)
        if proc.returncode:return False
        with gzip.open(tmp,'rt') as g:
            assert json.loads(next(g))['dataset']==n.removesuffix('.jsonl.gz')
            assert sum(1 for _ in g)==count
        tmp.replace(path)
        return True
    finally:
        tmp.unlink(missing_ok=True)
def postflight():
    prefix=f'export PYTHONPATH={mount}/source:{mount}/Phase_II:{mount}/base:{mount}/deps; export OPENBLAS_NUM_THREADS=1; '
    command=prefix+'exec nice -n 12 python3 -B '+shlex.join([mount+'/supplement_summary.py',root])
    raw=subprocess.check_output([*ssh,command],timeout=210)
    parsed=json.loads(raw)
    (data/'paired-resource-results.json').write_bytes(raw)
    target=shlex.quote(root+'/paired-resource-results.json')
    subprocess.run([*ssh,'cat > '+target],input=raw,timeout=25,check=True)
    figure=shlex.quote(root+'/supplement-resource-curves.png')
    subprocess.run([*ssh,prefix+'exec nice -n 15 python3 -B '+mount+'/supplement_plots.py '+target+' '+figure],
                   check=True,timeout=55)
    graphic=subprocess.check_output([*ssh,'cat '+figure],timeout=25)
    assert graphic.startswith(b'\x89PNG')
    (data/'supplement-resource-curves.png').write_bytes(graphic)
    return parsed
def report(summary):
    by=[r for r in summary['groups'] if r['split']=='test' and r['source']=='supplement']
    header=['# Line B supplement · Final acceptance','','Validation, Historical Test and work-limited controls passed the frozen population counts. Original high-share groups appear with separate provenance where exact receipts were available.','',
     '| Budget | Arm | Stable at 0.5° / 108 | Restricted recovery (s) | Final median (°) | Fresh / 4320 | Changed / 4320 |',
     '|---|---|---:|---:|---:|---:|---:|']
    for r in by:
        x=r['recovery']['0.5']
        end=f"{r['final_so3_deg'][0]:.5f}" if r['final_so3_deg'] else '—'
        header.append(f"| {r['slot']} | {r['arm']} | {x['count']} | {x['restricted_mean_s']:.3f} | {end} | {r['fresh']} | {r['changed']} |")
    low={r['arm']:r for r in by if r['slot']=='original-matched'}
    rows=[p for p in summary['paired'] if p['split']=='test' and p['slot']=='original-matched']
    ref=low['current--SchaulFixed']
    ordered=sorted((r for r in low.values() if r['arm']!='current--SchaulFixed'),
        key=lambda r:(-r['recovery']['0.5']['count'],r['recovery']['0.5']['restricted_mean_s']))
    best=ordered[0]
    effect=next(x['recovery_fraction'] for x in rows if x['arm']==best['arm'])
    cpu_ratio=best['full_optimizer_cpu_seconds']/ref['full_optimizer_cpu_seconds']
    header+=['','## Fixed original-sized deployment slot','',
      f"The highest-recovery alternative in this fixed slot is {best['arm']} with {best['recovery']['0.5']['count']}/108 stable recoveries. Fixed SGDSchaul has {ref['recovery']['0.5']['count']}/108. Whole-optimizer CPU is {cpu_ratio:.2f} times the fixed arm measured in this same slot. The paired scene-bootstrap recovery interval is {effect['ci95'] if effect else 'unavailable'}.",
      'The deployment decision also depends on first candidate cost, true changed-output availability, and next-arrival misses in the resource table. The original frozen B2 conclusion is retained.','',
      '[Full resource and paired results](paired-resource-results.json) · [Development timing freeze](FREEZE.json) · [Pilot admission](PILOT_ADMISSION.json)','']
    (data/'FINAL_SUPPLEMENT.md').write_text('\n'.join(header))
def deliver_pending(published, completed=False):
    pending=[]
    for n in ('MATH_ACCEPTANCE.json','FREEZE.json','PILOT_ADMISSION.json','SUPPLEMENT_COMPLETE.json','PROCESS_EXITED.json','BUDGET_REPLAY_ACCEPTANCE.json','FEU_RECOVERY_ACCEPTED.json','benchmark-DONE.json',
              'pilot-DONE.json','validation-DONE.json','test-DONE.json','feu-DONE.json'):
        if n in published:continue
        x=get(n)
        if x is not None:
            (data/n).write_text(json.dumps(x,indent=2)+'\n')
            pending.append(n)
    for n,(marker,count) in stage_paths.items():
        if n in published:continue
        if (data/n).exists() or (get(marker) is not None and archive_file(n,count)):
            pending.append(n)
    if completed and 'FINAL_SUPPLEMENT.md' not in published and (data/'historical-test-supplement.jsonl.gz').exists():
        report(postflight())
        pending.extend(['FINAL_SUPPLEMENT.md','paired-resource-results.json','supplement-resource-curves.png'])
    if pending:
        publish(pending,'Archive Line B supplement scientific receipts')
        published.update(pending)
        m['save']('published-files.json',sorted(published))
    return completed and 'FINAL_SUPPLEMENT.md' in published
m['save']('collector-ready.json',dict(id=pod,at=time.time(),root=root))
published=set(m['read']('published-files.json')) if (here/'published-files.json').exists() else set()
while time.time()+180<lease['end']:
    try:
        status=api('GET','pods/'+pod)['status']
        if status=='EXITED':
            m['save']('stopped.json',dict(id=pod,status=status,when=time.time()))
            break
        complete=get('SUPPLEMENT_COMPLETE.json') is not None
        process=get('PROCESS_EXITED.json')
        if process is not None:
            cmd = 'cd '+shlex.quote(root)+' && find test -type f -name "*.json" 2>/dev/null | wc -l'
            count=int(subprocess.check_output([*ssh,cmd],timeout=15))
            m['save']('test-checkpoint-count.json',dict(cells=count,at=time.time()))
            path=data/'test-checkpoint-count.json'
            path.write_text(json.dumps(dict(cells=count,required=2160,process=process),indent=2)+'\n')
            if not complete:
                try:
                    publish([path.name],'Record Line B resumable Historical Test checkpoint')
                except (OSError,ValueError,subprocess.SubprocessError):
                    pass
        closed=deliver_pending(published,complete)
        done=get('PROCESS_EXITED.json')
        if closed or (done is not None and (not complete or done.get('exit') != 0)):
            m['save']('workload-end.json',dict(done=done,complete=complete,at=time.time()))
            break
    except (OSError,ValueError,subprocess.SubprocessError) as error:
        print(datetime.datetime.now().isoformat(),type(error).__name__,flush=True)
    time.sleep(45)
for _ in range(15):
    try:
        if m['stop_owned'](lease):break
    except (OSError,ValueError):pass
    time.sleep(4)

# Capture final provider confirmation separately from metered scientific records.
from urllib.parse import urlencode
from datetime import timezone
stop_file=here/'stopped.json'
if stop_file.exists():
    try:
        stop=m['read']('stopped.json')
        at=datetime.datetime.now(timezone.utc)
        q=urlencode({'startTime':datetime.datetime.fromtimestamp(int(lease['name'].rsplit('-',1)[1])-3600,timezone.utc).isoformat(timespec='seconds'),
                     'endTime':at.isoformat(timespec='seconds'),'bucketSize':'hour'})
        bills=api('GET','billing/pods?'+q)['records']
        posted=sum(r['totalAmount'] for r in bills if r['podId']==pod)
        elapsed=stop['when']-int(lease['name'].rsplit('-',1)[1])
        (data/'supplement-stop-receipt.json').write_text(json.dumps(dict(provider='RunPod',status=stop['status'],
            provider_readback_at=at.isoformat(),posted_usd=posted,estimated_lease_charge_upper_usd=elapsed*.112778/3600,
            provider_bill_may_still_update=True),indent=2)+'\n')
        publish(['supplement-stop-receipt.json'],'Verify supplement provider shutdown')
    except (ValueError,OSError,subprocess.SubprocessError) as error:
        print(type(error).__name__,flush=True)
