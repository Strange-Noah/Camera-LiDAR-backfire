"""Compare 40 matched archived frames against the candidate, with explicit coverage."""
from pathlib import Path
from statistics import median
import json

def summary(data):
    values=[abs(x) for x in data if x is not None]
    return {'n':len(values),'median_abs':median(values),'max_abs':max(values)} if values else {'n':0}

p=Path(__file__).parent
original=json.loads((p/'../f4/validation-track0-historical-certificates.json').read_bytes())
result=json.loads((p/'sgr-f4-candidate.json').read_bytes())['frames']
assert len(original)==len(result)==40
rows=[]
for archived,recon in zip(original,result,strict=True):
    assert archived['frame']==recon['frame'] and archived['features']==recon['features']
    for history,candidate in zip(archived['oracle'],recon['frontier'],strict=True):
        assert history['delta_deg']==candidate['delta_deg']
        row={'frame':recon['frame'],'delta_deg':history['delta_deg'],
             'archived_status':history.get('status'),'primary_status':candidate['primary_status'],
             'secondary_status':candidate.get('secondary_status'),
             'archived_gamma':history.get('gamma_opt_rad2'),'candidate_gamma':candidate.get('primary_gamma'),
             'curvature_scale_delta':candidate['curvature_scale']-history['gamma_scale'],
             'bias_scale_delta':candidate['bias_scale']-history['bias_scale']}
        if row['candidate_gamma'] is not None:
            row['gamma_delta']=row['candidate_gamma']-row['archived_gamma']
            row['gamma_delta_scaled']=row['gamma_delta']/history['gamma_scale']
            row['primary_primal_residual']=candidate['primary_primal_residual']
            row['primary_primal_dual_gap']=candidate['primary_primal_dual_gap']
            row['secondary_gap']=candidate['secondary_gap']
            row['secondary_primal_residual']=candidate['secondary_primal_residual']
            row['secondary_dual_residual']=candidate['secondary_dual_residual']
            if history.get('weight_l2_squared') is not None:
                row['mean_square_delta']=candidate['reconstruction']['mean_square']-history['weight_l2_squared']/recon['features']
            for key in ('weight_rms_delta','weight_max_delta','construction_l2_delta','held_out_l2_delta','max_bank_loss_delta',
                        'reconstructed_best_error_deg','archived_best_error_deg'):
                if key in candidate: row[key]=candidate[key]
        rows.append(row)
stats={}
for delta in (0,.01,.05,.1,.25):
    group=[row for row in rows if row['delta_deg']==delta]
    stats[str(delta)]={k:summary(row.get(k) for row in group) for k in
        ('gamma_delta','gamma_delta_scaled','mean_square_delta','weight_rms_delta','weight_max_delta',
         'construction_l2_delta','held_out_l2_delta','max_bank_loss_delta','primary_primal_dual_gap',
         'secondary_gap','secondary_primal_residual','secondary_dual_residual','curvature_scale_delta','bias_scale_delta')}
    stats[str(delta)]['primary_within_recorded_scaled_tolerance']=sum(
        row.get('gamma_delta_scaled') is not None and abs(row['gamma_delta_scaled'])<=2e-6 for row in group)
    stats[str(delta)]['secondary_status_counts']={k:sum(row['secondary_status']==k for row in group)
                                                 for k in sorted(str(x) for x in {r['secondary_status'] for r in group})}
out={'status':'CANDIDATE_PARITY_MEASURED','synthetic_or_reconstructed_executable':True,
     'partition':'validation','tracks':1,'frames':40,'cases':200,'proof_scope':'Matched data, not solver source recovery.',
     'stats':stats,'rows':rows}
(p/'matched-history-comparison.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(stats['0.01']))
