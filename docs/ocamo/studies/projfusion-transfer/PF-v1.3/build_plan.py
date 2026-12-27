links,outlinks,group,sources,conds=[envelope[k] for k in ("links","outlinks","group","sources","conds")]
import io, json, pathlib, hashlib, os, time, traceback, requests, sys, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
base=Path('/kaggle/temp/pf12')
base.mkdir(parents=True,exist_ok=True)
def request_url(method,url,**kw):
    for n in range(3):
        try:
            r=requests.request(method,url,timeout=(15,120),**kw)
            r.raise_for_status()
            return r
        except Exception as exc:
            if n==2:
                raise RuntimeError('transfer '+str(getattr(getattr(exc,'response',None),'status_code',0))) from None
            time.sleep(2**n)
def sha(b):return hashlib.sha256(b).hexdigest()
def getkey(key):return request_url('GET',links[key]).content
def emit(name,obj):
    b=json.dumps(obj,sort_keys=True,ensure_ascii=False,indent=2).encode()
    write,read=outlinks[name]
    request_url('PUT',write,data=b).close()
    assert request_url('GET',read).content==b
    print('verified',name,len(b),sha(b),flush=True)
def brief(e):
    return [type(e).__name__,[(Path(v.filename).name,v.lineno) for v in traceback.extract_tb(e.__traceback__)[-5:]]]
"""PF-v1.3 planning only. No scores and no inference. Never substitute a new random matrix."""
import hashlib, json, math
from collections import defaultdict,Counter
import numpy as np
CAM=('CAM_FRONT','CAM_FRONT_RIGHT','CAM_FRONT_LEFT','CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT')
ARMS=(('6D','current'),('3D','current'),('6D','initial'),('3D','initial'))
COHORTS=('TEST150','M135','V35','T115','T565')
MODES=('test','outside','with_history','coverage','full')
def canonical(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def sha(x):
    return hashlib.sha256(x).hexdigest()
def task_names():
    return ['sigma%d_seed%d'%(1+i//5,i%5) for i in range(25)]+['clean']
def Q(grid,name,donor):
    if name=='clean':return np.eye(3)
    return np.array(grid[name][CAM[donor]],dtype=np.float64)
def check_grid(grid):
    assert set(grid)==set(task_names()[:-1])
    angles={}
    for name in task_names()[:-1]:
        assert set(grid[name])==set(CAM)
        assert len(set(canonical(x) for x in grid[name].values()))==6
        for j in range(6):
            q=Q(grid,name,j)
            assert q.shape==(3,3) and np.max(abs(q.T@q-np.eye(3)))<1e-9 and abs(np.linalg.det(q)-1)<1e-9
            angles[name,j]=math.degrees(math.acos(np.clip((np.trace(q)-1)*.5,-1,1)))
    return angles
def allocate(counts):
    # Fix full-cohort ranks before filtering or hardware assignment.
    result={}
    for group in COHORTS:
        names=[s for s,v in counts.items() if v['cohort']==group]
        names.sort(key=lambda s:(sha(('PF-v1.1|'+s).encode()),s))
        for r,s in enumerate(names):
            result[s]=dict(counts[s],rank=r,donors=[(r+i)%6 for i in range(25)]+[-1])
    assert len(result)==len(counts)
    return result
def bundle(record,mode):
    """Task tuple = condition index, camera, source index, arm index. Matched and legacy are views."""
    if mode not in MODES:raise ValueError(mode)
    g=record['cohort']
    assert g in COHORTS
    held=g in ('TEST150','M135','V35')
    run_matched=(g=='TEST150' or (held and mode!='test') or mode in ('coverage','full'))
    run_legacy=g in ('V35','T115') and mode in ('with_history','coverage','full')
    narms=4 if held or mode=='full' else 1
    for i,d in enumerate(record['donors']):
        for c in range(6):
            origin=c if i<25 else -1
            for a in range(4):
                m=run_matched and a<narms
                if m:yield (i,c,d,a),('matched','original') if run_legacy and d==origin else ('matched',)
                if run_legacy and not (m and d==origin):
                    yield (i,c,origin,a),('original',)
def authorized(plan,mode,positive,freeze):
    """Expand only after admission. Never infer holdout identities from the complement."""
    if not freeze or not positive or not set(positive)<=set(plan):raise ValueError('admission')
    for s in sorted(positive):
        for t,views in bundle(plan[s],mode):
            yield sha(canonical([freeze,s,t])),s,t,views
def summary(plan,grid):
    angles=check_grid(grid)
    out={}
    for cohort in COHORTS:
        sub=[r for r in plan.values() if r['cohort']==cohort]
        use=[Counter(x['donors'][i] for x in sub) for i in range(25)]
        v=[u[j] for u in use for j in range(6)]
        far=sum(angles[task_names()[i],d]>1 for r in sub for i,d in enumerate(r['donors'][:-1]))
        out[cohort]=dict(scenes=len(sub),frames=sum(r['frames'] for r in sub),donor_range=[min(v),max(v)],
                         paired_per_camera_gt1=far,paired_per_camera_0to1=len(sub)*25-far)
    budgets={}
    for mode in MODES:
        rows=n=frames=aliases=0
        detail={}
        sizes={}
        for s,r in plan.items():
            cache=(r['cohort'],r['rank']%6)
            if cache not in sizes:
                tasks=dict(bundle(r,mode))
                assert len(tasks)==sum(1 for _ in bundle(r,mode))
                sizes[cache]=len(tasks),sum(len(v)-1 for v in tasks.values())
            z,extra=sizes[cache]
            if not z:continue
            n+=1
            rows+=z
            frames+=z*r['frames']
            aliases+=extra*r['frames']
            detail[r['cohort']]=z
        budgets[mode]=dict(scenes=n,trajectories=rows,camera_updates=frames,planned_network_rows=3*frames,
                           reused_updates=aliases,trajectories_per_scene=detail)
    return dict(cohorts=out,budgets=budgets,grid_sha256=sha(canonical(grid)),candidate_sha256=sha(canonical(plan)),
                angles_deg=dict(min=min(angles.values()),max=max(angles.values()),mean=sum(angles.values())/150,
                                gt1=sum(x>1 for x in angles.values())))

try:
    scene_bytes=getkey('counts')
    grid_bytes=getkey('grid')
    counts=json.loads(scene_bytes)
    grid=json.loads(grid_bytes)
    assert len(counts)==1000 and sum(x['frames'] for x in counts.values())==40157
    assert all(counts[k]['cohort']==group.get(k,'T565') for k in counts)
    plan=allocate(counts)
    info=summary(plan,grid)
    info.update(counts_input=sha(scene_bytes),rotation_input=sha(grid_bytes))
    emit('plan.json',plan)
    emit('summary.json',info)
except Exception as e:emit('failure.json',brief(e))
