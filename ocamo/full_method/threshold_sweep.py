"""Frozen validation-derived threshold grid; unchanged cached short benchmark."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import short_benchmark as short
from final_preselection import digest, summarize
from preselection import scores
from run import prepare, write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=False)
    oldroot=Path('/workspace/results/ocamo/2026-11-13-support-preselection/preselection-streamed')
    expanded=Path('/workspace/results/ocamo/2026-11-16-scene-expansion-200')
    previous=json.loads((expanded/'executed/paired-results.json').read_text())
    config=json.loads((expanded/'executed/training-config.json').read_text())
    paths={'old_3609':Path('/workspace/results/ocamo/2026-11-16-unified-short/checkpoints/C_available-model.json'),
           'new_10000':expanded/'executed/final-model.json'}
    models={name:json.loads(path.read_text()) for name,path in paths.items()}
    hashes={name:digest(path) for name,path in paths.items()}
    assert hashes=={'old_3609':config['old_model_sha256'],'new_10000':config['new_model_sha256']}
    validation=json.loads((oldroot/'labels.json').read_text())['validation']
    enlarged=list(validation)
    allocation=json.loads((expanded/'plan/allocation.json').read_text())
    for scene in allocation['splits']['validation']:
        cached=json.loads((expanded/'executed/labels'/(scene+'.json')).read_text())
        assert cached['split']=='validation';enlarged.extend(cached['rows'])
    assert len(validation)==480 and len(enlarged)==1278
    grid={};validation_scores={}
    for name,rows in [('old_3609',validation),('new_10000',enlarged)]:
        values=scores(models[name],[r['features'] for r in rows]);assert np.isfinite(values).all()
        assert abs(float(np.quantile(values,.4))-models[name]['threshold'])<1e-12
        validation_scores[name]=[{'scene':r['scene'],'camera_token':r['camera_token'],'score':float(s)} for r,s in zip(rows,values)]
        levels=[{'setting':'reference','validation_quantile':.4,'threshold':models[name]['threshold']}]
        levels += [{'setting':label,'validation_quantile':q,'threshold':float(np.quantile(values,q))}
                   for label,q in [('q30',.3),('q20',.2),('q10',.1),('q05',.05),('q01',.01)]]
        levels.append({'setting':'accept_all','validation_quantile':None,'threshold':None})
        for row in levels:
            row['validation_acceptance_rate']=float(np.mean(values>=row['threshold'])) if row['threshold'] is not None else 1.
        assert all(row['threshold']<=models[name]['threshold'] for row in levels[:-1])
        grid[name]=levels
    write_json(out/'validation-scores.json',validation_scores)
    write_json(out/'grid.json',{'models':grid,'model_sha256':hashes,'score_rule':'score >= threshold',
               'accept_all_numeric':'negative infinity in memory; null in JSON',
               'grid_source':'respective frozen validation clean-score populations only',
               'validation_scores_sha256':digest(out/'validation-scores.json')})
    write_json(out/'grid-frozen.json',{'status':'FROZEN_BEFORE_ANY_SWEEP_TRAJECTORY','grid_sha256':digest(out/'grid.json')})
    print('GRID_FROZEN',json.dumps(grid),flush=True)
    inventory_path=Path('/workspace/results/ocamo/2026-11-09-full-method-gate-a/inventory-check/inventory.json')
    assert digest(inventory_path)==config['frozen_online_inventory_sha256']
    inventory=json.loads(inventory_path.read_text());protocol=short.protocol(inventory)
    write_json(out/'protocol.json',protocol)
    write_json(out/'off-reference.json',previous)
    original_quality,original_scores=short.quality_features,short.scores
    features_cache={};score_cache={};calls={'feature_computations':0,'feature_cache_hits':0,'score_computations':0,'score_cache_hits':0}
    def cached_quality(corners,lc,k,edges):
        key=(id(corners),id(k),id(edges),lc.tobytes())
        if key not in features_cache:
            value=original_quality(corners,lc,k,edges);value.setflags(write=False)
            features_cache[key]=value;calls['feature_computations']+=1
        else:calls['feature_cache_hits']+=1
        return features_cache[key]
    def cached_scores(model,x):
        x=np.asarray(x);key=(id(model['trees']),x.shape,x.tobytes())
        if key not in score_cache:
            value=original_scores(model,x);assert np.isfinite(value).all();value.setflags(write=False)
            score_cache[key]=value;calls['score_computations']+=1
        else:calls['score_cache_hits']+=1
        return score_cache[key]
    short.quality_features,short.scores=cached_quality,cached_scores
    results=[];online_scores=[];max_diff=0.;actual_executions=0
    try:
        for split in ['development','final']:
            for scene in protocol[split]:
                features_cache.clear()  # Avoid object-id reuse between released scene arrays.
                observations=inventory['scenes'][scene]['keyframes']['paired'][:40]
                assert len(observations)==40 and len({r['camera']['token'] for r in observations})==40
                frames=[prepare(Path('/workspace/datasets/nuscenes-validation'),r) for r in observations]
                for frame,obs in zip(frames,observations):frame['seconds']=(obs['camera']['timestamp']-observations[0]['camera']['timestamp'])/1e6
                for seed in protocol['seeds']:
                    omega=short.perturbation(scene,seed,.5)
                    vectors=[]
                    for frame in frames:
                        lc=frame['lc'].copy();lc[:3,:3]=lc[:3,:3] @ short.exp_rotation(omega)
                        vectors.append(cached_quality(frame['corners'],lc,frame['k'],frame['edges']))
                    frozen=next(r for r in previous if r['scene']==scene and r['seed']==seed)
                    for name,model in models.items():
                        values=np.array([cached_scores(model,v[None])[0] for v in vectors])
                        online_scores.append({'split':split,'scene':scene,'seed':seed,'model':name,
                                              'camera_tokens':[r['camera']['token'] for r in observations],'scores':values.tolist()})
                        repeated={}
                        for level in grid[name]:
                            threshold=level['threshold'];numeric=-np.inf if threshold is None else threshold
                            if numeric in repeated:
                                result=repeated[numeric]
                            else:
                                operating_model=dict(model,threshold=numeric)
                                result=short.trajectory(frames,scene,seed,.5,operating_model,'nuscenes',None)
                                repeated[numeric]=result;actual_executions+=1
                            assert result['accepted']==int(np.sum(values>=numeric))
                            if level['setting'] in ['reference','accept_all']:
                                ref=frozen[name] if level['setting']=='reference' else frozen['off']
                                assert result['accepted']==ref['accepted'] and result['updates']==ref['updates']
                                for left,right in zip(result['history'],ref['history']):
                                    diff=abs(left['residual_degrees']-right['residual_degrees']);max_diff=max(max_diff,diff);assert diff<1e-10
                            results.append({'split':split,'model':name,**level,'result':result})
                            print('RESULT',split,scene,seed,name,level['setting'],result['accepted'],result['updates'],result['final_degrees'],flush=True)
                    write_json(out/'trajectories.json',results)
                    write_json(out/'online-scores.json',online_scores)
    finally:short.quality_features,short.scores=original_quality,original_scores
    summary=[]
    for split in ['development','final','all']:
        off=[r['off'] for r in previous if split=='all' or r['split']==split]
        for name,levels in grid.items():
            for level in levels:
                rows=[r['result'] for r in results if r['model']==name and r['setting']==level['setting'] and (split=='all' or r['split']==split)]
                stats=summarize(rows);stats['improved']=sum(r['outcome']=='IMPROVED' for r in rows)
                stats['acceptance_rate']=stats['accepted']/(40*len(rows))
                pairs=[(r,next(o for o in off if o['scene']==r['scene'] and o['seed']==r['seed'])) for r in rows]
                stats['vs_off_wins']=sum(r['final_degrees']<o['final_degrees']-1e-8 for r,o in pairs)
                stats['vs_off_ties']=sum(abs(r['final_degrees']-o['final_degrees'])<=1e-8 for r,o in pairs)
                stats['vs_off_losses']=len(rows)-stats['vs_off_wins']-stats['vs_off_ties']
                stats['mean_error_minus_off']=stats['mean_final_degrees']-float(np.mean([o['final_degrees'] for o in off]))
                summary.append({'split':split,'model':name,**level,**stats})
    write_json(out/'summary.json',summary)
    with (out/'summary.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    with (out/'per-trajectory.csv').open('x',newline='') as f:
        fields=['split','model','setting','threshold','scene','seed','initial_degrees','final_degrees','accepted','updates','outcome','recovery_ratio']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in results:writer.writerow({k:(r[k] if k in r else r['result'][k]) for k in fields})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    combined=[r for r in summary if r['split']=='all']
    off_mean=float(np.mean([r['off']['final_degrees'] for r in previous]))
    colors={'old_3609':'#2878b5','new_10000':'#d45a28'}
    def draw(ax,panel):
        for name in models:
            rows=[r for r in combined if r['model']==name]
            rows=sorted([r for r in rows if r['threshold'] is not None],key=lambda r:r['threshold']) if panel==0 else sorted(rows,key=lambda r:r['acceptance_rate'])
            x=[r['threshold'] if panel==0 else 100*r['acceptance_rate'] for r in rows]
            y=[100*r['acceptance_rate'] if panel==0 else r['mean_final_degrees'] if panel==1 else r['updates'] for r in rows]
            ax.plot(x,y,'-o',color=colors[name],label=name.replace('_',' '),markersize=4)
            ref=next(r for r in rows if r['setting']=='reference')
            xx=ref['threshold'] if panel==0 else 100*ref['acceptance_rate']
            yy=100*ref['acceptance_rate'] if panel==0 else ref['mean_final_degrees'] if panel==1 else ref['updates']
            ax.scatter([xx],[yy],s=130,marker='*',color=colors[name],edgecolors='black',linewidths=.6,zorder=5)
        ax.grid(alpha=.2);ax.legend(fontsize=8)
        if panel==0:
            ax.axhline(100,color='gray',linestyle=':',linewidth=1);ax.set(xlabel='Acceptance threshold',ylabel='Observed acceptance (%)',title='A · Threshold vs acceptance')
            ax.text(.02,.97,'Accept-all: threshold = −∞\nStars: original operating points',transform=ax.transAxes,va='top',fontsize=8)
        elif panel==1:
            ax.axhline(off_mean,color='black',linestyle='--',linewidth=1,label='Off');ax.legend(fontsize=8)
            ax.set(xlabel='Observed acceptance (%)',ylabel='Mean final SO(3) error (°)',title='B · Acceptance vs calibration error')
        else:
            ax.axhline(360,color='black',linestyle='--',linewidth=1);ax.set(xlabel='Observed acceptance (%)',ylabel='Total valid optimizer updates',title='C · Acceptance vs valid updates')
    fig,axes=plt.subplots(1,3,figsize=(16,4.6))
    for i,ax in enumerate(axes):draw(ax,i)
    fig.suptitle('Frozen classifiers · same 12 trajectories × 40 observations · fixed validation-derived grid')
    fig.tight_layout();fig.savefig(out/'threshold-comparison.png',dpi=170);plt.close(fig)
    for i,name in enumerate(['threshold-acceptance','acceptance-error','acceptance-updates']):
        fig,ax=plt.subplots(figsize=(6,4));draw(ax,i);fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=170);plt.close(fig)
    assert {name:digest(path) for name,path in paths.items()}==hashes
    assert digest(out/'grid.json')==json.loads((out/'grid-frozen.json').read_text())['grid_sha256']
    write_json(out/'verification.json',{'status':'PASS','frozen_model_sha256':hashes,'original_thresholds_and_accept_all_max_history_difference':max_diff,
               'grid_frozen_before_online':True,'image_lidar_preparations':240,'cache':calls,'nominal_trajectories':len(results),
               'actual_trajectory_executions':actual_executions,'improvement_definition':'Existing classify_final, tolerance1e-8degree and valid updates',
               'core_pipeline_changed':False,'new_training':False,'publication':'LOCAL_ONLY'})
    write_json(out/'complete.json',{'status':'EXECUTED','settings_per_model':7,'paired_trajectories_per_setting':12})


if __name__=='__main__':main()
