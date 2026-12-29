"""Read-only post-freeze scoring. No truth input to proposal or publication."""
from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation
from panel import ARMS,compare
from cloudio import ensure,digest,enc,fetch,persist,progress

def err(u,q):
    u=np.asarray(u)
    if not u.size:return np.empty(0)
    return np.linalg.norm(Rotation.from_matrix(u@q.T).as_rotvec(degrees=True),axis=-1)
def outcome(e,initial,moved):
    inside=e<=1.;i=np.flatnonzero(inside)
    tail=np.flatnonzero(~inside)
    return dict(terminal=float(e[-1]),stable=bool(inside[-5:].all()),damage=bool(not inside.all()),
                fine=bool(e[-1]<=.25),first=int(i[0]+1) if len(i) else None,
                reexit=bool(len(i) and not inside[i[0]:].all()),
                stable_start=(int(tail[-1]+2) if len(tail) else 1) if inside[-5:].all() else None,
                harmful=int(np.sum(np.diff(np.r_[initial,e])>.05)),idle=not bool(moved),
                reduction=float(initial-e[-1]))
def score(blob,q,n):
    from private_worker import records
    from solver import audit
    ensure(audit(records(blob),n)==8*n,'episode')
    q=np.array(q,float)
    initial=float(err(np.eye(3),q))
    logs=[]
    for z in records(blob):
        if not logs:
            X=np.array(z['anchor']['X']);c=-X[:3,:3].T@X[:3,3]
        u=z['U'];p=z['pools'];w=z['weak']
        included=dict(original=z['old']['pool'],additional=z['expanded']['pool'],weak=w,
                      lines=u[p['B']],combined=u[p['C']],placebo=u[p['N']])
        def minimum(pool):
            d=err(pool,q)
            return float(np.min(d)) if len(d) else None
        hit={}
        for label,pool in included.items():
            active=pool[np.linalg.norm(pool-np.eye(3),axis=(1,2))>1e-12]
            hit[label]=[len(pool),len(active),minimum(pool),minimum(active)]
        r=dict(t=z['t'],pools=hit,sources=len(z['old']['source']['idx']),arms={})
        for a,v in z['states'].items():
            pool=z['old']['pool'] if a=='R' else u[p[a]]
            h=v['leader'];Q=v['output'];Y=Q@X[:3]
            coarse=float(err(pool[h],q));final=float(err(Q,q))
            drift=float(np.linalg.norm(-Y[:,:3].T@Y[:,3]-c))
            ensure(drift<1e-7,'drift')
            group=dict(coarse=coarse,error=final,nearest=minimum(pool),drift=drift,moved=v['moved'],
                       gate=v['reason'],gap=v['gap'],picked=v['choice'] is not None)
            if a!='R':
                stats=v['table'][h]
                group.update(rank_ratio=float(stats[-3]/max(1.e-15,stats[0])),support=int(stats[3]),
                    current=float(stats[5]),reserved=float(stats[6]),largest=float(stats[7]),
                    history_only=bool(stats[0]>0 and stats[5]==0),peak=digest(pool[h].tobytes()))
            r['arms'][a]=group
        logs.append(r)
    summary={}
    for a in ARMS:
        rows=[v['arms'][a] for v in logs]
        errors=np.array([v['error'] for v in rows])
        summary[a]=outcome(errors,initial,any(v['moved'] for v in rows))
    summary['hold']=outcome(np.full(n,initial),initial,False)
    return dict(initial=initial,summary=summary,frames=logs)
def execute(job):
    ensure(job['prediction_lock'] and job['tasks'],'lock')
    import json
    lookup=json.loads(fetch(job['truth']))
    receipts=[]
    for item in job['tasks']:
        ensure(item['blob'][1] and item['uid'] in job['prediction_lock'] and
            job['prediction_lock'][item['uid']]==item['blob'][1],'prediction binding')
        from private_worker import read_episode
        data=score(read_episode(item['blob']),lookup[item['uid']]['q'],job['n'])
        r=persist(item['result'],enc(data));receipts.append(dict(uid=item['uid'],**r))
        progress(job,'scored',count=len(receipts))
    return dict(results=receipts)

def stability(pop,plan,scored):
    """Paired scene means at each view and over all six views, with equal log companion."""
    from prepare_v import CAM
    ensure(set(plan)==set(scored) and len(plan)==10872,'locked population')
    result={}
    for field,events in [('stable',range(8,14)),('damage',[1]),('damage',range(2,8)),('fine',range(2,8))]:
        acc=defaultdict(list)
        for uid,(s,c,j,n) in plan.items():
            if j not in events:continue
            r=scored[uid]
            acc[s,c].append([float(r[a][field]) for a in ARMS])
        for cohort in ('dev','extension','all'):
            scenes=sorted(s for s in pop if cohort=='all' or (pop[s]['split']=='extension')==(cohort=='extension'))
            ensure(all(len(acc[s,c])==len(events) for s in scenes for c in CAM),'paired')
            x=np.array([[np.mean(acc[s,c],0) for c in CAM] for s in scenes])
            labels=[pop[s]['log'] for s in scenes]
            for k,c in enumerate((*CAM,'all')):
                y=x[:,k] if k<len(CAM) else x.mean(1)
                for a,b in ('CB','CN','CU','GC','CR','GR','BA','WR'):
                    diff=y[:,ARMS.index(a)]-y[:,ARMS.index(b)]
                    result['/'.join([cohort,field,str(events[0]),c,a+b])]=compare(labels,diff)
    return result
