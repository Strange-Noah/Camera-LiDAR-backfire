"""Single final LogitBoost extension and frozen Off/old-On/new-On comparison."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from expanded_preselection import available_keyframes, labeled
from final_preselection import digest, summarize
from preselection import fit, scores
from preselection_study import evaluate
from run import prepare, write_json
from short_benchmark import protocol, trajectory


def population(rows):
    return {'frames':len(rows),'scenes':len({r['scene'] for r in rows}),
            'classes':dict(Counter(r['label'] for r in rows))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output; out.mkdir(parents=True, exist_ok=False)
    labels_dir = out/'labels'; labels_dir.mkdir()
    allocation = json.loads((args.plan/'allocation.json').read_text())
    acquired = json.loads((out.parent/'acquisition/complete.json').read_text())
    assert acquired['status'] == 'ACQUIRED' and acquired['missing_files'] == 0
    original = Path('/workspace/results/ocamo/2026-11-13-support-preselection/preselection-streamed')
    prior = Path('/workspace/results/ocamo/2026-11-16-unified-short/checkpoints')
    frozen_prior = Path('/workspace/results/ocamo/2026-11-16-final-preselection/executed')
    records = json.loads((original/'labels.json').read_text())
    previous_training = json.loads((prior/'expanded-labels.json').read_text())['train']
    previous_path = prior/'C_available-model.json'
    previous = json.loads(previous_path.read_text())
    old_audit = json.loads((original/'audit.json').read_text())
    inventory_path = Path('/workspace/results/ocamo/2026-11-09-full-method-gate-a/inventory-check/inventory.json')
    inventory = json.loads(inventory_path.read_text()); frozen_protocol = protocol(inventory)
    frozen_source = json.loads((frozen_prior/'paired-results.json').read_text())
    assert len(previous_training) == 3609
    assert digest(previous_path) == 'b3b056dbf24c012d1aa0c22458f45a4379c0f003c81805bb86527ed59bd99301'
    observations, _ = available_keyframes([Path(acquired['dataset_root'])], [])
    new_scenes = set.union(*(set(v) for v in allocation['splits'].values()))
    assert set(observations) == new_scenes and len(new_scenes) == 200
    assert not new_scenes & set(allocation['excluded_existing_scenes'])
    assert all(len(observations[s]) == allocation['scene_keyframe_counts'][s] for s in new_scenes)
    target_new = min(10000-len(previous_training), sum(len(observations[s]) for s in allocation['splits']['train']))
    selection = {s:[] for s in allocation['splits']['train']}
    remaining = target_new
    for i in range(max(len(observations[s]) for s in selection)):
        for scene in selection:
            if remaining and i < len(observations[scene]):
                selection[scene].append(observations[scene][i]); remaining -= 1
    assert remaining == 0 and all(selection.values())
    added = {split:[] for split in ('train','validation','test')}
    for split, scenes in allocation['splits'].items():
        for scene in scenes:
            chosen = selection[scene] if split == 'train' else observations[scene]
            rows = list(labeled(scene, chosen))
            assert len(rows) == len(chosen)
            write_json(labels_dir/(scene+'.json'), {'split':split,'rows':rows})
            added[split].extend(rows)
            print('LABELED',split,scene,len(rows),'cumulative',len(added[split]),flush=True)
    training = previous_training + added['train']
    validation = records['validation'] + added['validation']
    test = records['test'] + added['test']
    groups = [{r['scene'] for r in rows} for rows in (training,validation,test)]
    groups.append(set(frozen_protocol['development']+frozen_protocol['final']))
    assert not any(a & b for i,a in enumerate(groups) for b in groups[i+1:])
    assert len(training) == allocation['expected_training_frames'] == 10000
    assert len({r['camera_token'] for r in training}) == len(training)
    model = fit([r['features'] for r in training],[r['label'] for r in training])
    model['threshold'] = float(np.quantile(scores(model,[r['features'] for r in validation]),.4))
    write_json(out/'final-model.json',model)
    evaluations = {'original_validation':records['validation'],'original_test':records['test'],
                   'enlarged_validation':validation,'enlarged_test':test}
    classification = {}
    for name, checkpoint in [('old_3609',previous),('new_10000',model)]:
        classification[name] = {split:{column:evaluate(rows,scores(checkpoint,[r[column] for r in rows]),checkpoint['threshold'],column)
                                      for column in ('features','runtime_plus','runtime_minus')}
                                for split,rows in evaluations.items()}
    write_json(out/'classification.json',classification)
    original_manifest = list(csv.DictReader((frozen_prior/'training-manifest.csv').open()))
    physical = {o['camera']['token']:(scene,o) for scene, obs in observations.items() for o in obs}
    with (out/'training-manifest.csv').open('x',newline='') as stream:
        writer = csv.writer(stream); writer.writerow(['scene','camera_token','lidar_token','root','camera_filename','lidar_filename','label'])
        for row in original_manifest:
            writer.writerow([row[k] for k in ['scene','camera_token','lidar_token','root','camera_filename','lidar_filename','label']])
        for row in added['train']:
            scene, obs = physical[row['camera_token']]
            writer.writerow([scene,row['camera_token'],obs['lidar']['token'],obs['root'],obs['camera']['filename'],obs['lidar']['filename'],row['label']])
    write_json(out/'evaluation-manifest.json',{split:[{'scene':r['scene'],'camera_token':r['camera_token'],'label':r['label']} for r in rows] for split,rows in evaluations.items()})
    config = {'source_base_commit':'9379e947ad9400e7ab9657566ea15479d73ff92f',
              'populations':{'training':population(training),**{k:population(v) for k,v in evaluations.items()}},
              'allocation_seed':0,'training_random_seed':None,'training_seed_explanation':'Unchanged learner/labels are deterministic; no stochastic operation',
              'benchmark_seeds':[0,1],'feature_dimension':42,'rounds':100,'target_training_frames':10000,
              'validation_rejection_quantile':.4,'old_threshold_unchanged':previous['threshold'],'new_threshold':model['threshold'],
              'old_model_sha256':digest(previous_path),'new_model_sha256':digest(out/'final-model.json'),
              'allocation_sha256':digest(args.plan/'allocation.json'),'requested_files_sha256':digest(args.plan/'requested-files.csv'),
              'training_manifest_sha256':digest(out/'training-manifest.csv'),'evaluation_manifest_sha256':digest(out/'evaluation-manifest.json'),
              'frozen_online_inventory_sha256':digest(inventory_path),'original_label_cache_sha256':digest(prior/'expanded-labels.json'),
              'training_scenes':sorted(groups[0]),'validation_scenes':sorted(groups[1]),'test_scenes':sorted(groups[2]),
              'new_unused_training_frames':allocation['new_keyframes']['train']-target_new,
              'model_fitting':'Exactly one new model; no architecture changes or parameter search'}
    write_json(out/'training-config.json',config)
    write_json(out/'protocol.json',frozen_protocol)
    write_json(out/'frozen.json',{'status':'FROZEN_BEFORE_ONLINE','model_sha256':digest(out/'final-model.json'),'config_sha256':digest(out/'training-config.json')})
    print('MODEL_FROZEN',json.dumps(config['populations']),flush=True)
    pairs = []; reproduction_max = 0.
    for split in ('development','final'):
        for scene in frozen_protocol[split]:
            obs = inventory['scenes'][scene]['keyframes']['paired'][:40]
            assert len(obs) == 40 and len({r['camera']['token'] for r in obs}) == 40
            frames = [prepare(Path('/workspace/datasets/nuscenes-validation'),r) for r in obs]
            for frame,record in zip(frames,obs):frame['seconds']=(record['camera']['timestamp']-obs[0]['camera']['timestamp'])/1e6
            for seed in frozen_protocol['seeds']:
                arms = {name:trajectory(frames,scene,seed,.5,cp,'nuscenes',None)
                        for name,cp in [('off',None),('old_3609',previous),('new_10000',model)]}
                assert all(r['omega_radians']==arms['off']['omega_radians'] for r in arms.values())
                frozen_row = next(r for r in frozen_source if r['scene']==scene and r['seed']==seed)
                for name,prior_arm in [('off','off'),('old_3609','on')]:
                    for field in ['initial_degrees','final_degrees','recovery_ratio']:
                        diff=abs(arms[name][field]-frozen_row[prior_arm][field]);reproduction_max=max(reproduction_max,diff);assert diff < 1e-10
                    assert arms[name]['accepted']==frozen_row[prior_arm]['accepted'] and arms[name]['updates']==frozen_row[prior_arm]['updates']
                pairs.append({'split':split,'scene':scene,'seed':seed,**arms})
                write_json(out/'paired-results.json',pairs)
                print('PAIRED',split,scene,seed,{k:v['final_degrees'] for k,v in arms.items()},flush=True)
    summary = {split:{arm:summarize([r[arm] for r in pairs if split=='all' or r['split']==split])
                      for arm in ['off','old_3609','new_10000']} for split in ['development','final','all']}
    write_json(out/'summary.json',summary)
    with (out/'paired-results.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['split','scene','seed','initial_degrees']+[a+'_'+k for a in ['off','old_3609','new_10000'] for k in ['final_degrees','accepted','updates','recovery_ratio']])
        for r in pairs:w.writerow([r['split'],r['scene'],r['seed'],r['off']['initial_degrees']]+[r[a][k] for a in ['off','old_3609','new_10000'] for k in ['final_degrees','accepted','updates','recovery_ratio']])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for ax,split in zip(axes,['development','final']):
        for i,row in enumerate(r for r in pairs if r['split']==split):
            ax.plot([0,1,2],[row[a]['final_degrees'] for a in ['off','old_3609','new_10000']],'-o',color=plt.cm.tab10(i),alpha=.85)
        ax.set_xticks([0,1,2],['Off','On: 3,609','On: 10,000']);ax.set_title(split.capitalize()+' · 6 paired trajectories');ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Final SO(3) error (degrees; lower is better)')
    fig.suptitle('Same 40 observed frames · frozen scenes, perturbations and seeds')
    fig.tight_layout();fig.savefig(out/'paired-comparison.png',dpi=180);plt.close(fig)
    assert digest(out/'final-model.json')==config['new_model_sha256']
    write_json(out/'verification.json',{'status':'PASS','training_frames':10000,'training_scenes':len(groups[0]),
               'scene_disjoint':True,'original_frozen_populations_unchanged':True,'all200_new_scenes_in_preallocated_roles':True,
               'paired_trajectories':12,'arms':3,'frames_per_trajectory':40,'old_off_reproduction_max_absolute_difference':reproduction_max,
               'original_model_unchanged':digest(previous_path)==config['old_model_sha256'],'model_frozen_before_online':True,'publication':'LOCAL_ONLY'})
    write_json(out/'complete.json',{'status':'EXECUTED','training_frames':10000,'paired_trajectories':len(pairs),'preselection_investigation_closed':True})
    print('ALL_REQUESTED_EXPERIMENTS_COMPLETE',flush=True)


if __name__ == '__main__':
    main()
