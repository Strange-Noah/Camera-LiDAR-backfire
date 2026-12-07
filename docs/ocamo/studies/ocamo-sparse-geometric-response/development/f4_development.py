"""One frozen Validation trajectory. Segregate candidate F4 parity and independent E1/E2."""
from time import perf_counter
import json
import numpy as np
from f4_candidate import solve, DELTAS
from sgr_pilot import concentration, order, SEEDS
from phase_iii.geometry import rotation_error

def extract_bank(i,fetch):
    task=f'I-bank-{i:02}'
    with np.load(fetch(task,'matrix.npz'),allow_pickle=False) as bank:
        return bank['feature_ids'],bank['feature_losses'],bank['rotations_rad']

def pilot(track,check,commit,fetch,optional):
    tr=track.track
    independent=[]; parity=[]
    banks=(0,9,19,29,39)
    for i in range(40):
        check()
        started=perf_counter()
        sl=slice(track.offsets[i],track.offsets[i+1])
        p=tr.response
        raw=track.frame(i)
        ids=raw['id']
        n=len(ids)
        old=raw['teacher']
        e,camera=raw['evaluator'],raw['camera']
        visible,loss,_,neighbors=e.terms(camera,np.zeros(3))
        from phase_ii.line_b.derivatives import feature_derivatives
        g=np.zeros(n); h=np.zeros(n)
        if visible.any():
            _,grad,hess=feature_derivatives(camera.points[visible],camera.intrinsic,camera.tree.data[neighbors[visible]])
            g[visible]=np.linalg.norm(grad,axis=1);h[visible]=np.linalg.norm(hess,axis=(1,2))
        odd,even=p.odd[sl],p.even[sl]
        q=np.column_stack((odd/p.scale_a,even/p.scale_c))
        strength=np.linalg.norm(q,axis=1)
        margin=(even-2*np.abs(odd)/p.radii)/p.scale_c
        positive=np.maximum(margin,0).sum(axis=1)
        adverse=np.maximum(-margin,0).sum(axis=1)
        rankings={name:order(ids,s) for name,s in {'Current Loss':np.abs(loss),'Current gradient':g,'Current Hessian':h,'GT offline reference':strength}.items()}
        rankings.update({f'Random {seed}':order(ids,np.zeros(n),seed) for seed in SEEDS})
        total=strength.sum()
        truth=np.zeros(n,dtype=bool)
        truth[rankings['GT offline reference'][:int(np.ceil(.1*n))]]=True
        def selection(selected):
            omitted=np.ones(n,dtype=bool); omitted[selected]=False
            k=len(selected); overlap=int(truth[selected].sum())
            ideal=strength[rankings['GT offline reference'][:k]].sum()
            norm=float(np.linalg.norm(q[omitted].sum(axis=0)))
            bound=float(strength[omitted].sum())
            assert norm<=bound+1e-8*max(1.,bound)
            return {'count':k,'mass_recall':float(strength[selected].sum()/total) if total else None,
                    'relative_capture':float(strength[selected].sum()/ideal) if ideal else None,
                    'top10_overlap':overlap,'top10_recall':overlap/int(truth.sum()),
                    'top10_precision':overlap/k if k else None,
                    'adverse_mass_recall':float(adverse[selected].sum()/adverse.sum()) if adverse.sum() else None,
                    'omitted_net_norm':norm,'omitted_mass_bound':bound}
        archived_min=float(old.min())
        assert archived_min>=-2e-7
        nonnegative_oracle=np.maximum(old,0)
        metrics={name:concentration(ids,score) for name,score in
                 {'GT Loss':np.abs(p.gt_feature_loss[sl]),'current_loss':np.abs(loss),'current_gradient':g,
                  'current_curvature':h,'gt_q':strength,'gt_q_energy':strength**2,'gt_positive':positive,
                  'gt_adverse':adverse,'oracle_intervention':np.abs(old-1)*strength,
                  'oracle_weighted':nonnegative_oracle*strength}.items()}
        selectors={name:{str(frac):selection(rank[:int(np.ceil(frac*n))])
                         for frac in (.01,.05,.1,.2,.5,1.)} for name,rank in rankings.items()}
        selectors['Natural current visibility']=selection(np.flatnonzero(visible))
        selectors['Natural-size random']={str(seed):selection(rankings[f'Random {seed}'][:int(visible.sum())])
                                          for seed in SEEDS}
        independent.append({'frame':i,'features':n,'visible':int(visible.sum()),'gt_zero':int((strength==0).sum()),
                            'gt_active_current_invisible':int((~visible&(strength>0)).sum()),
                            'cancellation':float(np.linalg.norm(q.sum(axis=0))/total) if total else None,
                            'archived_weight_min':archived_min,'concentration':metrics,'selectors':selectors,'wall_s':perf_counter()-started})
    commit('sgr-dev-independent',{'partition':'validation','track':0,'frames':independent,
                                  'scope':'Partial E1/E2 development; no selector freeze or Test access'})
    for i in range(40):
        check()
        started=perf_counter()
        sl=slice(track.offsets[i],track.offsets[i+1])
        raw=track.frame(i)
        ids=raw['id']; old=raw['teacher']
        packet_weights=raw['packet']['weights']
        assert len(packet_weights)==10
        row={'frame':i,'features':len(ids),'frontier':[]}
        for j,delta in enumerate(DELTAS):
            check()
            saved=packet_weights[5+j]
            archived=saved if np.isfinite(saved).all() else None
            outcome,weight=solve(tr.response.odd[sl],tr.response.even[sl],delta,archived)
            if weight is not None and archived is not None:
                outcome['construction_l2_delta']=float(np.linalg.norm(raw['p']@(weight-archived)))
                outcome['held_out_l2_delta']=float(np.linalg.norm(raw['bh']@(weight-archived)))
                outcome['held_out_minimum_reconstructed']=float(np.min(raw['bh']@weight))
                outcome['held_out_minimum_archived']=float(np.min(raw['bh']@archived))
                if i in banks and j==1:
                    bank_ids,matrix,rotations=extract_bank(i,fetch)
                    np.testing.assert_array_equal(ids,bank_ids)
                    rec,orig=matrix@weight,matrix@archived
                    err=np.rad2deg(rotation_error(track.gt,rotations))
                    outcome.update(max_bank_loss_delta=float(np.max(np.abs(rec-orig))),
                                   reconstructed_best_error_deg=float(err[np.argmin(rec)]),
                                   archived_best_error_deg=float(err[np.argmin(orig)]))
            row['frontier'].append(outcome)
        row['wall_s']=perf_counter()-started
        parity.append(row)
    commit('sgr-f4-candidate',{'partition':'validation','track':0,'frames':parity,
                                'scope':'Candidate reconstruction only. Gamma retained as variable with fixed primary lower floor.'})
