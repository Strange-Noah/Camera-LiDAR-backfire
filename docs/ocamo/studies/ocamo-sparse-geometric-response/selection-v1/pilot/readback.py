"""Read-only pilot integrity check. Requires only the standard library."""
import json
import math
from pathlib import Path
import sys
from inputs import N,REG,require,sha

def verify(out,source):
    def read(name):
        return json.loads((out/name).read_bytes())
    finish=read('complete.json')
    keys={'blind%d.json'%i for i in range(N)}|{'start.json','offline.json'}
    require(set(finish['outputs'])==keys and finish['frames']==N,'missing results')
    require({p.name for p in out.iterdir()}==keys|{'complete.json'},'unexpected files')
    for name,h in finish['outputs'].items():
        require(sha((out/name).read_bytes())==h,'damaged '+name)
    start=read('start.json')
    require(source in ('synthetic','train_inner_72_first_six') and start['type']==source,'source')
    require(start['registration']==(REG if source!='synthetic' else None),'registration')
    require(not start['official_science'] and not start['historical_parity'],'mislabelled')
    here=Path(__file__).resolve().parent
    for p in [here/'run.py',here/'diagnostic.py',here/'inputs.py',here.parent/'check_design.py']:
        require(start['source_sha256'][p.name]==sha(p.read_bytes()),'source '+p.name)
    require(start['source_sha256']['original.py']=='16e9b2f75ec883b3d597229d9209bbcc8d1ad6d831a22d94b6b7e77eea56524b','kernel')
    prior=[]
    calls=0
    for i in range(N):
        rec=read('blind%d.json'%i)
        require(rec['frame']==i and rec['n']>0 and 0<len(rec['winners']),'frame')
        require(rec['prior_available']==any(v is not None for v in prior[-5:]),'history')
        require(all(j is None or 0<=j<722 for j in list(rec['winners'].values())+
                    list(rec['window'].values())),'held index')
        require(rec['current'] is None or 0<=rec['current']<728,'discovery index')
        prior.append(rec['current'])
        require(rec['support']['random']==math.ceil(.05*rec['n']),'support')
        require(set(rec['closed'])=={'sd','all'},'closure methods')
        for log in rec['closed'].values():
            require(0<=log['calls']<=12 and log['decision'] in ('MOVE','KEEP','NO_RESULT'),'search')
            calls+=log['calls']
    data=read('offline.json')
    rows=data['rows']
    names=['G']+[f'{r:g}{s:+d}{a}' for r in (.01,.5,2,5) for a in 'xyz' for s in (1,-1)]
    if data['competitor']:
        names.append('blind_competitor')
    require([r['center'] for r in rows]==names and len(rows)==finish['centers'],'center list')
    lp_ok=qp_ok=qp_attempted=0
    failures={}
    for i,r in enumerate(rows):
        if r['status']!='lp_ok':
            require(r['status'].startswith('lp_') and 'variants' not in r,'lp status')
            failures[r['status']]=failures.get(r['status'],0)+1
            continue
        lp_ok+=1
        require(set(r['variants'])==({'strict','relaxed'} if i<7 else {'strict'}),'paired versions')
        for label,z in r['variants'].items():
            qp_attempted+=1
            floor=r['gamma_lp']-2e-6 if label=='strict' else max(0.,.9*r['gamma_lp']-2e-6)
            require(abs(z['floor']-floor)<1e-12,'floor')
            if not z['accepted']:
                continue
            qp_ok+=1
            require(z['violation']<=2e-7 and z['r_prim']<=2e-7 and z['gamma_qp']>=floor-2e-7,'residual')
            require(z['held_pairs']==64 and 0<=z['held_positive_pairs']<=64,'held probes')
    return dict(source=source,frames=N,lp_attempted=len(rows),lp_ok=lp_ok,lp_failure=failures,
                qp_attempted=qp_attempted,qp_ok=qp_ok,solver_calls=calls,
                digest=sha((out/'complete.json').read_bytes()),integrity='passed',formal=False)

if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1]),sys.argv[2]),sort_keys=True))
