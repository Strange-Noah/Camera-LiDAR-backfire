"""All score values here are artificial and contain no sensor results."""
from panel import panel
from layout import allocate,check_grid,task_names,CAM,ARMS
from design import conditions
def exercise(plan,grid):
    angles=check_grid(grid)
    subset=sorted(k for k,v in plan.items() if v['cohort']=='TEST150')
    logs={s:'mock%d'%(j%15) for j,s in enumerate(subset)}
    rows=[]
    for s in subset:
        r=plan[s]
        for i in conditions(r['rank']):
            d=r['donors'][i];k=task_names()[i]
            angle=angles[k,d] if i<25 else 0
            for c in CAM:
                for j,(a,b) in enumerate(ARMS):
                    v=[4.,2.,3.,1.5][j]+.3*(c!=CAM[0])
                    y=dict(e0=angle,e1=angle,eT=v,stable=False,any_damage=True,dT_cm=0,max_cm=0)
                    rows.append(dict(scene=s,condition=k,donor=d,camera=c,arm=a,crop=b,score=y))
    result=panel(rows,plan,grid,logs)
    assert abs(result['views']['degrees_five_mean']['mean']-.3)<1e-9
    assert abs(result['factorial']['far/eT/CAM_BACK/interaction']['mean']-.5)<1e-9
    for bad in [rows[:-1],rows+[rows[0]]]:
        try:panel(bad,plan,grid,logs)
        except ValueError:pass
        else:raise AssertionError('incomplete or duplicate schedule accepted')
    return result['counts']
if __name__=='__main__':
    from cloud import meta
    print(exercise(meta('pf13-1227plan/plan.json'),meta('pf13-1227meta/rotations.json')))

