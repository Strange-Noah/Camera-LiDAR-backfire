"""V0.2-138. Positive manifest only. Nothing reads the identities of held-out tests."""
from collections import Counter,defaultdict
from cloudio import ensure,digest,enc
from prepare_v import CAM
from itertools import product
import numpy as np
from scipy.spatial.transform import Rotation
from collections.abc import Mapping

ARMS=tuple('RABWNUCG')
SEED=20261228
def key(*args):return digest(enc(['v02-138',*args]))
def select(base,eligible):
    """Inputs are approved development metadata keyed by scene token. No predictions."""
    check=lambda r:r['release']=='trainval' and r['approved_dev'] is True and r['log'] and 39<=r['frames']<=41 and r['streams']==7
    ensure(len(base)==18 and all(check(r) and r['frames']==40 for r in base.values()),'legacy manifest')
    ensure(Counter(r['split'] for r in base.values())=={'fit':12,'inner':2,'validation':4},'legacy split')
    old={r['log'] for r in base.values()}
    ensure(len(old)==10,'old log join')
    ensure(all(check(r) for r in eligible.values()),'development allowlist')
    groups=defaultdict(list)
    for k,r in eligible.items():
        if k not in base and r['log'] not in old:groups[r['log']].append(k)
    ensure(sum(map(len,groups.values()))>=120,'too few eligible scenes')
    # Maximize trip coverage first. Stratify within each round before tie-breaking.
    used=set();strata=Counter();result=dict(base)
    while len(used)<120:
        left=sorted(groups,key=key)
        for log in left:
            if len(used)==120:break
            def rank(s):
                r=eligible[s]
                tags=[(k,r.get(k,'unknown')) for k in ('location','night','rain','rig')]
                return (sum(strata[t] for t in tags),not r.get('m135',False),key(s))
            s=min(groups[log],key=rank);groups[log].remove(s)
            if not groups[log]:del groups[log]
            for k in ('location','night','rain','rig'):strata[k,eligible[s].get(k,'unknown')]+=1
            used.add(s);result[s]=dict(eligible[s],split='extension')
    ensure(len(result)==138 and not old.intersection(eligible[s]['log'] for s in used),'log isolation')
    return result

def matrix(pop):
    out={}
    for s,r in pop.items():
        for c in CAM:
            for j in range(int(r['split']=='extension'),14):
                uid=key('episode',s,c,j)
                ensure(uid not in out,'repeated episode')
                out[uid]=(s,c,j,r['frames'])
    ensure(len(out)==10872 and Counter(j for s,c,j,f in out.values())=={0:108,**dict.fromkeys(range(1,14),828)},'population')
    return out

def perturbation(j,legacy=None):
    ensure(0<=j<14,'event')
    if j==0:
        ensure(legacy is not None,'no synthetic historical initializations')
        q=np.array(legacy,dtype=float)
    elif j==1:q=np.eye(3)
    else:q=Rotation.from_rotvec(np.eye(3)[(j-2)%6//2]*(.5 if j<8 else 5)*(-1 if j%2 else 1),degrees=True).as_matrix()
    ensure(q.shape==(3,3) and np.max(abs(q@q.T-np.eye(3)))<1e-8 and abs(np.linalg.det(q)-1)<1e-8,'rotation')
    return q

def blind(X,packet,q):
    X=np.array(X,float);Y=X.copy();Y[:3]=q.T@X[:3]
    ensure(np.max(abs(Y[:3,:3].T@Y[:3,3]-X[:3,:3].T@X[:3,3]))<1e-8,'center')
    ensure(np.max(abs(q@Y[:3]-X[:3]))<1e-8,'chain')
    return dict(X=Y.tolist(),packet=packet)

def compare(cluster,diff):
    """Equal weight within scene before entry. Re-sample logs, never camera frames."""
    cluster=np.array(cluster);u,idx=np.unique(cluster,return_inverse=True)
    y=np.asarray(diff,float);ensure(y.shape==cluster.shape and len(u)>1 and np.isfinite(y).all(),'paired')
    n=np.bincount(idx);s=np.bincount(idx,y);mu=s/n
    draws=np.random.default_rng(SEED).integers(0,len(u),(10000,len(u)))
    def summary(a,v,leave):
        return dict(point=float(a),ci95=np.percentile(v,[2.5,97.5]).tolist(),
                    leave_range=[float(leave.min()),float(leave.max())],
                    sign_stable=bool(a!=0 and np.all(leave*a>0)))
    return dict(logs=len(u),scenes=len(y),
                scene=summary(y.mean(),s[draws].sum(1)/n[draws].sum(1),(s.sum()-s)/(n.sum()-n)),
                log=summary(mu.mean(),mu[draws].mean(1),(mu.sum()-mu)/(len(mu)-1)))

def test():
    def row(i,g):
        return dict(release='trainval',approved_dev=True,log=str(i),frames=40,streams=7,split=g)
    base={str(i):row(i%10,'fit' if i<12 else 'inner' if i<14 else 'validation') for i in range(18)}
    pool={str(i):row(i%57,'candidate') for i in range(20,400)}
    a=select(base,pool);b=select(base,dict(reversed(list(pool.items()))))
    assert a==b and len(set(r['log'] for r in a.values()))==57
    m=matrix(a);assert sum(x[-1] for x in m.values())*8==3479040
    for j in range(1,14):
        x=np.eye(4);x[:3,3]=[1,3,-2]
        blind(x,[],perturbation(j))
    for bad in [dict(pool,x=dict(row(84,'candidate'),approved_dev=False)),{},dict(pool,x=dict(row(99,'candidate'),release='test'))]:
        try:select(base,bad)
        except ValueError:continue
        raise AssertionError('scope')
    assert compare([0,0,0,1,2],[1,1,1,-1,-1])['log']['point']<0
    print('synthetic manifest OK',len(a),len(m))
if __name__=='__main__':test()
