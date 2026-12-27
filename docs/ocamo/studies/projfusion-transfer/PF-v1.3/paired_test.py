from paired import compare_views
from layout import CAM
def run():
    rows=[]; expected=[]
    for s in range(4):
        for seed in range(5):
            for i,c in enumerate(CAM):
                cond=f'sigma1_seed{seed}'
                rows.append((s,'log'+str(s//2),cond,seed,c,2,0.2+i*.1,i==0))
                expected.append((s,cond,seed,c))
    v=compare_views(rows,expected)
    assert abs(v['degrees_five_mean']['mean']-.3)<1e-12
    assert v['stable_rate_five_mean']['mean']==-1 and v['degrees_five_mean']['logs']==2
    try: compare_views(rows[1:],expected)
    except ValueError:pass
    else:raise AssertionError('missing match')
    return dict(n=len(rows),gaps=len(v),expected_degrees=.3,logs=2,missing_rejected=True)
if __name__=='__main__':print(run())
