"""Reconstruct selected diagnostics in the original CPU environment, no labels.
Use expand() from ballot3 for the frame. Supply the verified original front and
anchor packet, not the reduced first-frame X alone, to reconstruct geometry.
"""
import numpy as np
from cloudio import ensure
from supplement import Frame
from fusion import rank,measure,matches,score,linear

def order(z,arm):
    state=z['states'][arm]
    if arm=='R':return state['rank'],state['peaks']
    stats=[]
    for row in state['table']:
        stats.append(dict(zip(('total','geo','cost','clusters','n','current','audit','largest','eig'),
                              [*row[:8],row[8:]])))
    r=rank(arm,z['U'][z['pools'][arm]],stats)
    ensure(all(r[k]==state[k] for k in ('leader','runner','gap','reason')),'ranking mismatch')
    return r['rank'],r['peaks']

def window(z,scan,image,anchor,observation):
    t=z['t']
    ensure(len(scan)==len(image)==len(anchor['packet']) and 0<=t<len(scan),'inputs')
    result=[]
    for j in range(max(0,t-4),t+1):
        K,M,_,_=anchor['packet'][j]
        result.append(Frame(j,scan[j],image[j],K,np.asarray(M),np.asarray(anchor['X']),observation))
    return result

def inspect_pose(z,w,arm,i):
    """i is the local index in an arm pool, not the position in sorted rank."""
    ensure(arm in ('A','B','W','N','U','C','G') and 0<=i<len(z['pools'][arm]),'new arm')
    ensure([f.t for f in w]==list(range(max(0,z['t']-4),z['t']+1)),'causal order')
    domain='lines' if arm=='A' else 'weak' if arm=='W' else 'all'
    h=z['pools'][arm][i];U=z['U'][h]
    r=z['members'][domain];pos=h if domain=='all' else i
    start=int(r['counts'][:pos].sum());end=start+int(r['counts'][pos])
    ids=np.column_stack([r[k][start:end] for k in ('frame','kind','src','dst')])
    raw=[measure(f,U[None]) for f in w]
    pairs=[matches(f,x,1,domain)[0] for f,x in zip(w,raw)]
    mode='U' if arm=='U' else 'C'
    v=score(w,U,pairs,[mode])[mode]
    ensure(np.array_equal(ids,np.column_stack([v['frame'],v['edges'][:,2:5]])),'changed assignment')
    table=np.array([v[k] for k in ('total','geo','cost','clusters','n','current','audit','largest')]+list(v['eig']))
    ensure(np.array_equal(table,z['states'][arm]['table'][i]),'changed evidence')
    J,_,s=linear(v['a'],v['m'],U)
    H=J.transpose(0,2,1)@J/s[:,None,None]
    info=np.einsum('i,ijk->jk',v['w'],H)
    return dict(alternatives=raw,assignment=ids,weights=v['w'],cluster=v['c'],information=info)

def full_check(records,scan,image,anchor,observation):
    from solver import episode
    from ballot3 import compare
    count=0
    for old,(z,_) in zip(records,episode(scan,image,anchor,observation),strict=True):
        compare(z,old);count+=1
    ensure(count==len(scan),'reconstruction coverage')
    return count

