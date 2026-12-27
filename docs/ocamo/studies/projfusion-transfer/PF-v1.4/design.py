"""Predeclared TEST150, ten rotations and identity. Never admits a test task for smoke."""
from layout import CAM, ARMS, Q, canonical, sha, task_names, check_grid
from collections import Counter
import numpy as np

def conditions(rank):
    x,y=divmod(rank//6,5)
    return [5*((x+2*t)%5)+(y+t+j)%5 for j in range(2) for t in range(5)]+[25]

def check(plan,grid):
    angles=check_grid(grid)
    selection={s:r for s,r in plan.items() if r['cohort']=='TEST150'}
    assert sorted(v['rank'] for v in selection.values())==list(range(150))
    count,dist=Counter(),Counter()
    frames=0
    for s,r in selection.items():
        a=conditions(r['rank'])
        assert len(set(a))==11 and a[-1]==25
        for block in [a[:5],a[5:10]]:
            assert len(set(i//5 for i in block))==len(set(i%5 for i in block))==5
        n=0
        for i in a[:-1]:
            d=r['donors'][i]
            assert d==(r['rank']+i)%6
            count[i,d]+=1
            n+=int(angles[task_names()[i],d]>1)
        dist[n]+=1
        frames+=r['frames']
    assert len(count)==150 and set(count.values())=={10} and min(dist)>=8 and frames==6008
    return dict(scenes=150,frames=frames,trajectories=150*264,updates=frames*264,
        effective_repeats=dict(dist),matrices=len(count),multiplicity=10,
        plan=sha(canonical(plan)),grid=sha(canonical(grid)))

def tasks(s,row,grid,A,B,freeze):
    from prepare import initial
    jobs=[];score={}
    for i in conditions(row['rank']):
        d=row['donors'][i]
        name=task_names()[i]
        for c,cam in enumerate(CAM):
            true=initial(A,B[cam],np.eye(3))
            noisy=initial(A,B[cam],Q(grid,name,d))
            assert np.linalg.norm(np.linalg.inv(noisy)[:3,3]-np.linalg.inv(true)[:3,3])<1e-9
            group=sha(canonical([freeze,s,cam,name]))
            for a,(arm,crop) in enumerate(ARMS):
                key=sha(canonical([freeze,s,[i,c,d,a]]))
                jobs.append(dict(id=key,camera=cam,arm=arm,crop=crop,start=noisy,seed_key=group))
                score[key]=dict(true=true,scene=s,camera=cam,condition=name,views=('matched',),
                    cohort=row['cohort'],donor=d,group=group,arm=arm,crop=crop)
    assert len(jobs)==len(score)==264
    return jobs,score
