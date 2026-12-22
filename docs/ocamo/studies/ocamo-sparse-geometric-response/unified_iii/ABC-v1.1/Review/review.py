"""Descriptive reanalysis only. Input: verified ABC-v1.1 event_metrics.csv.gz."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent
arms = ['Hold','O','C2-Open','C0-A0','C0-A1','C0-A2','C0-A3','C2-A0','C2-A1','C2-A2','C2-A3','B1','B2','C-N']
def save(k, rows):
    pd.DataFrame(rows).to_csv(P/(k+'.csv'),index=False,float_format='%.10g')

def review(source):
    data = pd.read_csv(source,compression='gzip')
    keys = ['split','track','e','repeat','method']
    assert len(data)==30768 and not data.duplicated(keys).any()
    assert set(data.arm)==set(arms)
    data['seed']=data.seed.fillna(-1).astype(int)
    data['layer']=np.where(data.band=='original', np.where(data.eligible,'original_far','original_near'),data.band)
    data['endpoint']=data.stable.fillna(data.active)
    ctrl=data[data.arm!='Hold'].copy()
    ctrl['static_success']=ctrl.endpoint.eq(1)&ctrl.moves.eq(0)
    ctrl['zero_move']=ctrl.moves.eq(0)
    ctrl['silent']=ctrl.fresh.eq(0)
    ctrl['relapse']=ctrl.confirm.eq(1)&ctrl.held.eq(0)
    ctrl['late_recovery']=ctrl.stable.eq(1)&ctrl.held.eq(0)
    ctrl['unstable_held']=ctrl.held.eq(1)&ctrl.stable.eq(0)
    grp=['split','layer','arm']
    out=[]
    for key,g in ctrl.groupby(grp):
        # Each layer is balanced within method. Constant factors cancel in these descriptive totals.
        assert g.groupby('track').size().nunique()==1
        assert g.groupby(['track','e','seed']).size().nunique()==1
        far=bool(g.eligible.all())
        assert far or not g.eligible.any()
        rec=dict(zip(grp,key),n=len(g),tracks=g.track.nunique(),success=g.endpoint.sum(),
                 static_success=g.static_success.sum(),zero_move=g.zero_move.sum(),silent=g.silent.sum(),
                 confirm=g.confirm.sum(),held=g.held.sum(),lost_after_confirm=g.relapse.sum(),
                 stable_after_loss=g.late_recovery.sum() if far else None,
                 held_without_stability=g.unstable_held.sum() if far else None,
                 moves=g.moves.sum(),harm=g.harm.sum(),fresh=g.fresh.sum(),frames=len(g)*40,
                 mean_A=g.A.mean(),mean_E=g.E.mean(),mean_cap=g.cap.mean(),
                 mean_change_E=g.E.mean()-g.initial.mean(),over=g.over.sum(min_count=1))
        if far:
            assert rec['success']==rec['held']+rec['stable_after_loss']-rec['held_without_stability']
        out.append(rec)
    save('outcomes_by_start',out)
    # Baselines paired in the same block are broadcast only for within-seed differences.
    # For fixed arms this does not change their marginal mean or track count.
    pairs=[(f'{g}-A{i}',g+'-A0') for g in ('C0','C2') for i in (1,2,3)]
    pairs += [('C2-Open','C2-A0'),('B1','C2-A0'),('B1','C2-A1'),('B2','C2-A1'),('B2','B1'),
              ('C-N','C2-A0'),('C-N','C2-A1'),('C-N','B2')]
    parts=[];stats=[]
    for (split,layer),q in ctrl.groupby(['split','layer']):
        for candidate,ref in pairs:
            u=q[q.arm==candidate];w=q[q.arm==ref]
            if u.empty or w.empty:continue
            idx=['track','scene','e','repeat']
            if w.seed.nunique()>1:idx+=['seed']
            z=u.merge(w,on=idx,suffixes=('_c','_r'),validate='many_to_one')
            assert len(z)==len(u) and z.groupby('track').size().nunique()==1
            if split=='validation':
                assert (z.worker_c==z.worker_r).all() and (z.cpu_c==z.cpu_r).all()
            assert (z.initial_c-z.initial_r).abs().max()<1e-7
            info=dict(split=split,layer=layer,candidate=candidate,reference=ref)
            z['cell']=(2*z.endpoint_c+z.endpoint_r).astype(int)
            z['dE']=z.E_c-z.E_r
            z['dA']=z.A_c-z.A_r
            track=z.groupby('track')[['dA','dE']].mean()
            stats.append(dict(**info,n=len(z),tracks=len(track),endpoint_pp=100*(z.endpoint_c-z.endpoint_r).mean(),
                              cap_s=(z.cap_c-z.cap_r).mean(),dA=z.dA.mean(),dE=z.dE.mean(),
                              fresh_pp=100*(z.fresh_rate_c-z.fresh_rate_r).mean(),move_pp=100*(z.move_rate_c-z.move_rate_r).mean(),
                              E_better=(track.dE < -1e-9).sum(),E_tied=(track.dE.abs()<=1e-9).sum(),E_worse=(track.dE>1e-9).sum(),
                              A_better=(track.dA < -1e-9).sum(),A_tied=(track.dA.abs()<=1e-9).sum(),A_worse=(track.dA>1e-9).sum()))
            for i,name in enumerate(('neither','only_reference','only_candidate','both')):
                f=z[z.cell==i]
                parts.append(dict(**info,outcome=name,n=len(f),paired=len(z),candidate_E=f.E_c.mean(),
                                  reference_E=f.E_r.mean(),E_contribution=f.dE.sum()/len(z),A_contribution=f.dA.sum()/len(z)))
            assert abs(sum(t['E_contribution'] for t in parts[-4:])-z.dE.mean())<1e-9
    save('paired',stats);save('decomposition',parts)
    # Original full-population contributions are in degrees per paired replay, across all 24 tracks.
    f=pd.DataFrame(parts).query("split=='validation' and layer in ['original_near','original_far']").copy()
    f['all24_contribution']=f.E_contribution*f.layer.map({'original_near':4/24,'original_far':20/24})
    save('original_contributions',f)
    ref=pd.read_csv(P.parent/'Final'/'main.csv')
    for (split,b,arm),g in data.groupby(['split','band','arm']):
        h=ref[(ref.split==split)&(ref.band==b)&(ref.arm==arm)]
        assert len(h)==1
        for m in ['stable','cap','active','A','E','confirm','held','fresh_rate','move_rate']:
            assert np.isclose(g[m].mean(),h[m].iloc[0],atol=1e-7,rtol=0,equal_nan=True)
    print(len(ref),'rows reproduced,',len(stats),'contrasts,',len(parts),'cells')

if __name__=='__main__':review(sys.argv[1])
