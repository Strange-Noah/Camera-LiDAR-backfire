"""Read and check the private raw artifacts and emit a timing-only public reduction."""
from control import *
from readback import verify
from concurrent.futures import ThreadPoolExecutor
from statistics import mean,median
import tempfile,math
def stats(a):
    return dict(n=len(a),total=sum(a),mean=mean(a),median=median(a),minimum=min(a),maximum=max(a)) if a else dict(n=0,total=0.)
def reduce():
    sizes=inventory();names=sorted(k for k in sizes if '/' not in k or k.startswith('real/'))
    with ThreadPoolExecutor(5) as pool: files=dict(zip(names,pool.map(get,[P+k for k in names])))
    assert all(len(b)==sizes[k] for k,b in files.items())
    load=lambda k:json.loads(files[k+'.json'])
    spec,lease,done,release,created,host=map(load,('spec','lease','done','released','created','host-readback'))
    assert sha(files['spec.json'])==done['freeze']==lease['freeze'] and spec['registration']==REG
    assert spec['code']==meta(files['source.json'])
    archive=load('source')
    for k,v in archive['source'].items():assert sha(v.encode())==spec['sources'][k]['sha256']
    for k,v in archive['ops'].items():assert meta(v.encode())==spec['operations'][k]
    assert host['done']==meta(files['done.json']) and host['objects']==done['objects']
    assert done['verified'] and done['grant_deleted'] and done['grant_checked'] and release['by_id']==404
    for k,v in done['objects'].items():assert meta(files[k])==v
    with tempfile.TemporaryDirectory() as temp:
        out=Path(temp)
        for k,v in files.items():
            if k.startswith('real/'):(out/Path(k).name).write_bytes(v)
        verdict=verify(out,'train_inner_72_first_six')
        assert host['readback']==done['real']==verdict
    syn=json.loads(archive['source']['pilot/selfcheck.json'])
    assert syn['tests']==done['tests'] and all(done['synthetic'][k]==v for k,v in syn['verified_runs'][0].items() if k!='digest')
    start=load('real/start')
    assert start['source_sha256']==syn['code'] and start['versions']==syn['packages']
    assert len(start['affinity'])==1 and start['python'].startswith('3.12.') and start['opencv']==syn['opencv']
    assert start['historical_parity']==start['official_science']==False
    raw=load('real/offline')['rows'];frames=[load('real/blind%d'%i) for i in range(6)]
    assert [r['frame'] for r in frames]==list(range(6))
    timing=load('timings')
    cols=['run.py.__init__','run.py.inspect_frame','run.py.proxy','run.py.peaks','run.py.temporal','run.py.move','diagnostic.py.audit','inputs.py.download','inputs.py.restore','run.py.experiment','check_design.py.scores','diagnostic.py.solve','diagnostic.py.delta_loss']
    assert all(k in timing for k in cols)
    assert len(timing['run.py.move'])==12 and len(timing['diagnostic.py.solve'])==len(raw)
    inc={k:stats(timing[k]) for k in cols}
    strict=[z['variants']['strict'] for z in raw if z['status']=='lp_ok']
    relaxed=[z['variants']['relaxed'] for z in raw[:7] if z['status']=='lp_ok']
    lp=[r['lp_s'] for r in raw]
    qp=[v['qp_s'] for v in strict+relaxed]
    pairs=sum(all(x['accepted'] for x in r['variants'].values())for r in raw[:7] if r['status']=='lp_ok')
    assert len(lp)==verdict['lp_attempted'] and len(qp)==verdict['qp_attempted']
    def h(x):return x['accepted']
    offline=dict(lp=stats(lp),lp_feasible=stats([r['lp_s'] for r in raw if r['status']=='lp_ok']),
       lp_infeasible=stats([r['lp_s'] for r in raw if r['status']=='lp_2']),qp=stats(qp),
       strict=stats([v['qp_s'] for v in strict]),relaxed=stats([v['qp_s'] for v in relaxed]),
       strict_accepted=sum(map(h,strict)),relaxed_accepted=sum(map(h,relaxed)),paired_accepted=pairs,
       center_wall=stats([r['seconds'] for r in raw]),infeasible=sum(r['status']=='lp_2'for r in raw),
       failures=[r['status']for r in raw if r['status'] not in ('lp_ok','lp_2')],
       accepted_statuses=sorted(set(x['status'] for x in strict+relaxed if h(x))),
       rejected_statuses=[x['status'] for x in strict+relaxed if not h(x)])
    per=[]
    for i,r in enumerate(frames):
        hist=sum(x['current'] is not None for x in frames[max(0,i-5):i])
        assert r['prior_available']==bool(hist) and r['n']>0
        per.append(dict(frame=i+1,visible=r['n'],history=hist,prior=r['prior_available'],bank_s=r['bank_s'],static_s=r['static_s'],
           score_calls=r['score_calls'],init_s=timing['run.py.__init__'][i],temporal_s=timing['run.py.temporal'][i],
           proxy_s=timing['run.py.proxy'][i],**{k+'_'+col:r['closed'][k][col] for k in ('sd','all')for col in ('calls','kernel_s')}))
    total=load('real/complete')['elapsed'];t0=lease['t0']
    steps={k:{t:d[t] for t in ['wall_s','user_s','system_s','maxrss_kib','code']} for k,d in done['steps'].items()}
    assert all(v['code']==0 for v in steps.values())
    cpu=steps['real']['user_s']+steps['real']['system_s']
    cost=created['cost']
    assert created['cpu']['vcpuCount']==2 and cost==spec['nominal_hourly_usd'] and not created.get('mounts')
    proc=timing['process_s']
    obj=dict(freeze=done['freeze'],scope=start['type'],real=verdict,synthetic=done['synthetic'],synthetic_tests=done['tests'],
          registration=REG,hardware=start['hardware'],cpu=start['cpu_model'],threads=1,vcpu=2,memory_gb=created['cpu']['memory'],disk_gb=created['disk'],
          python=start['python'],versions=start['versions'],opencv=start['opencv'],diagnostic=offline,steps=steps,inclusive_s=inc,per_frame=per,
          pilot_elapsed_s=total,process_s=proc,cpu_s=cpu,process_cpu_percent=100*cpu/proc,allocated_cpu_percent=50*cpu/proc,
          main_bank=stats([r['bank_s'] for r in frames]),steady_bank=stats([r['bank_s'] for r in frames[1:]]),
          all_kernel=stats([r['closed']['all']['kernel_s'] for r in frames]),sd_kernel=stats([r['closed']['sd']['kernel_s']for r in frames]),
          static=stats([r['static_s'] for r in frames]),host_clock_utc=st(t0),skew_s=done['r2_clock_diff_s'],
          worker_start_s=done['start']-t0,worker_end_s=done['end']-t0,worker_s=done['end']-done['start'],
          host_verified_s=host['checked_at']-t0,absent_s=release['seconds_to_absence'],closure_s=release['checked_at']-t0,compute_usd_h=cost,
          created_s=dt.datetime.fromisoformat(created['createdAt'].replace('Z','+00:00')).timestamp()-t0,
          lp_coverage='First frame only. Engineering directions. No historical T2 or scale equivalence.',official_science=False)
    for k in ('main_bank','steady_bank','static','all_kernel','sd_kernel'):assert obj[k]['minimum']>=0
    assert obj['closure_s']<1800 and done['end']<t0+1490 and done['steps']['real']['end']<t0+1320
    assert sum(f['sd_calls']+f['all_calls'] for f in per)==verdict['solver_calls']
    assert len(spec['inputs'])==13
    root=HERE/'public';root.mkdir(exist_ok=True)
    (root/'timing.json').write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n')
    (root/'environment.txt').write_bytes(files['environment.txt'])
    (HERE/'raw-index.json').write_bytes(encode({k:meta(v)for k,v in files.items()}))
    print('verified',verdict,'s',total,'process',proc,'CPU',cpu,'LP',len(lp),'QP',len(qp),'pairs',pairs)
if __name__=='__main__':reduce()
