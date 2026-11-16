"""One final bounded training extension followed immediately by frozen On/Off pairs."""
import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from expanded_preselection import available_keyframes, labeled
from preselection import fit, scores
from preselection_study import evaluate
from run import prepare, write_json
from short_benchmark import protocol, trajectory


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(rows):
    final = [r['final_degrees'] for r in rows]
    return {'trajectories': len(rows), 'mean_initial_degrees': float(np.mean([r['initial_degrees'] for r in rows])),
            'mean_final_degrees': float(np.mean(final)), 'median_final_degrees': float(np.median(final)),
            'improved': sum(r['final_degrees'] < r['initial_degrees'] for r in rows),
            'accepted': sum(r['accepted'] for r in rows), 'updates': sum(r['updates'] for r in rows),
            'zero_updates': sum(r['updates'] == 0 for r in rows),
            'mean_final_initial_ratio': float(np.mean([r['recovery_ratio'] for r in rows])),
            'median_final_initial_ratio': float(np.median([r['recovery_ratio'] for r in rows])),
            'mean_relative_recovery': float(np.mean([r['relative_reduction'] for r in rows]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=False)
    prior = Path('/workspace/results/ocamo/2026-11-16-unified-short/checkpoints')
    original = Path('/workspace/results/ocamo/2026-11-13-support-preselection/preselection-streamed')
    inventory_path = Path('/workspace/results/ocamo/2026-11-09-full-method-gate-a/inventory-check/inventory.json')
    audit = json.loads((original/'audit.json').read_text())
    records = json.loads((original/'labels.json').read_text())
    training = json.loads((prior/'expanded-labels.json').read_text())['train']
    previous_path = prior/'C_available-model.json'
    previous = json.loads(previous_path.read_text())
    inventory = json.loads(inventory_path.read_text())
    frozen_protocol = protocol(inventory)
    excluded = set(audit['splits']['validation'] + audit['splits']['test'] + audit['frozen_online_scenes'])
    groups = [set(audit['splits'][s]) for s in ('train', 'validation', 'test')]
    groups.append(set(audit['frozen_online_scenes']))
    assert not any(a & b for i, a in enumerate(groups) for b in groups[i+1:])
    assert len(training) == 3609 and len({r['camera_token'] for r in training}) == 3609
    roots = sorted(p for p in Path('/workspace/datasets').iterdir() if (p/'v1.0-trainval/sample.json').is_file())
    observations, _ = available_keyframes(roots, audit['frozen_online_scenes'])
    allowed = sorted(s for s, rows in observations.items() if s not in excluded and len(rows) >= 8)
    by_camera = {o['camera']['token']: (s, o) for s in allowed for o in observations[s]}
    seen = {r['camera_token'] for r in training}
    assert seen <= by_camera.keys(), 'Previously trained physical frames unavailable'
    assert {r['scene'] for r in training} == groups[0]
    capacity = len(by_camera)
    target = min(10000, capacity)
    for scene in allowed:
        extra = [r for r in observations[scene] if r['camera']['token'] not in seen][:max(0, target-len(training))]
        if extra:
            training.extend(labeled(scene, extra))
            seen.update(r['camera']['token'] for r in extra)
            write_json(out/'training-labels.json', {'train': training})
            print('TRAINING_LABELS', scene, len(training), flush=True)
        if len(training) == target:
            break
    assert len(training) == target and len(seen) == len(training)
    assert not {r['scene'] for r in training} & excluded
    if len(training) == 3609:
        shutil.copyfile(previous_path, out/'final-model.json')
        action = 'Reused identical maximum-valid frozen 3609-frame checkpoint; no redundant retraining'
    else:
        model = fit([r['features'] for r in training], [r['label'] for r in training])
        model['threshold'] = float(np.quantile(scores(model, [r['features'] for r in records['validation']]), .4))
        write_json(out/'final-model.json', model)
        action = 'Trained exactly one final checkpoint with unchanged LogitBoost and validation quantile'
    model = json.loads((out/'final-model.json').read_text())
    with (out/'training-manifest.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['scene', 'camera_token', 'lidar_token', 'root', 'camera_filename', 'lidar_filename', 'label'])
        for row in training:
            scene, obs = by_camera[row['camera_token']]
            assert scene == row['scene']
            writer.writerow([scene, row['camera_token'], obs['lidar']['token'], obs['root'], obs['camera']['filename'], obs['lidar']['filename'], row['label']])
    split_manifest = {s: [{'scene': r['scene'], 'camera_token': r['camera_token'], 'label': r['label']} for r in records[s]] for s in ('validation', 'test')}
    write_json(out/'evaluation-manifest.json', split_manifest)
    classification = {}
    for name, checkpoint in [('previous_3609', previous), ('final', model)]:
        classification[name] = {}
        for split in ('validation', 'test'):
            rows = records[split]
            classification[name][split] = {column: evaluate(rows, scores(checkpoint, [r[column] for r in rows]), checkpoint['threshold'], column) for column in ('features', 'runtime_plus', 'runtime_minus')}
    write_json(out/'classification.json', classification)
    config = {'source_commit': 'bf1d3c2a42c8048db9ff0428b32f9f5e03fcbd7f',
              'target_frames': 10000, 'training_frames': len(training), 'shortfall': max(0, 10000-len(training)),
              'training_scenes': len({r['scene'] for r in training}), 'class_counts': dict(Counter(r['label'] for r in training)),
              'physical_eligible_capacity': capacity, 'roots_checked': list(map(str, roots)),
              'eligible_scene_frames': {s: len(observations[s]) for s in allowed},
              'frozen_splits': audit['splits'], 'excluded_online': audit['frozen_online_scenes'],
              'random_seed': None, 'seed_explanation': 'Learner, scene extension order and labels deterministic; no randomized training operation',
              'benchmark_seeds': [0, 1], 'feature_dimension': 42, 'rounds': 100, 'validation_rejection_quantile': .4,
              'action': action, 'previous_model_sha256': digest(previous_path), 'final_model_sha256': digest(out/'final-model.json'),
              'training_manifest_sha256': digest(out/'training-manifest.csv'),
              'evaluation_manifest_sha256': digest(out/'evaluation-manifest.json'), 'inventory_sha256': digest(inventory_path),
              'label_cache_sha256': digest(prior/'expanded-labels.json')}
    write_json(out/'training-config.json', config)
    write_json(out/'protocol.json', frozen_protocol)
    write_json(out/'frozen.json', {'status': 'FROZEN_BEFORE_ONLINE', 'model_sha256': digest(out/'final-model.json'), 'config_sha256': digest(out/'training-config.json')})
    print('MODEL_FROZEN', len(training), 'shortfall', config['shortfall'], flush=True)
    pairs = []
    for split in ('development', 'final'):
        for scene in frozen_protocol[split]:
            obs = inventory['scenes'][scene]['keyframes']['paired'][:40]
            assert len(obs) == 40 and len({r['camera']['token'] for r in obs}) == 40
            frames = [prepare(Path('/workspace/datasets/nuscenes-validation'), r) for r in obs]
            for frame, record in zip(frames, obs):
                frame['seconds'] = (record['camera']['timestamp']-obs[0]['camera']['timestamp'])/1e6
            for seed in frozen_protocol['seeds']:
                off = trajectory(frames, scene, seed, .5, None, 'nuscenes', None)
                on = trajectory(frames, scene, seed, .5, model, 'nuscenes', None)
                assert off['omega_radians'] == on['omega_radians'] and off['initial_degrees'] == on['initial_degrees']
                assert [r['seconds'] for r in off['history']] == [r['seconds'] for r in on['history']]
                pairs.append({'split': split, 'scene': scene, 'seed': seed, 'off': off, 'on': on})
                write_json(out/'paired-results.json', pairs)
                print('PAIR', split, scene, seed, off['final_degrees'], on['final_degrees'], flush=True)
    summary = {split: {arm: summarize([r[arm] for r in pairs if split == 'all' or r['split'] == split]) for arm in ('off', 'on')} for split in ('development', 'final', 'all')}
    write_json(out/'summary.json', summary)
    with (out/'paired-results.csv').open('x', newline='') as stream:
        fields = ['split', 'scene', 'seed', 'initial_degrees', 'off_final', 'on_final', 'off_accepted', 'on_accepted', 'off_updates', 'on_updates', 'off_final_initial_ratio', 'on_final_initial_ratio']
        writer = csv.writer(stream); writer.writerow(fields)
        for r in pairs:
            writer.writerow([r['split'], r['scene'], r['seed'], r['off']['initial_degrees'], *[r[a]['final_degrees'] for a in ('off', 'on')], *[r[a]['accepted'] for a in ('off', 'on')], *[r[a]['updates'] for a in ('off', 'on')], *[r[a]['recovery_ratio'] for a in ('off', 'on')]])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, split in zip(axes, ('development', 'final')):
        subset = [r for r in pairs if r['split'] == split]
        for i, row in enumerate(subset):
            ax.plot([0, 1], [row['off']['final_degrees'], row['on']['final_degrees']], '-o', color=plt.cm.tab10(i), alpha=.85, label=f"{row['scene'][:6]} / seed {row['seed']}")
        ax.set_xticks([0, 1], ['Preselection Off', 'Preselection On'])
        ax.set_title(f'{split.capitalize()} (6 paired trajectories)')
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Final SO(3) error (degrees; lower is better)')
    fig.suptitle(f'Frozen {len(training):,}-frame model · 40 observed frames · sigma 0.5° per axis')
    fig.tight_layout(); fig.savefig(out/'paired-comparison.png', dpi=180); plt.close(fig)
    assert digest(out/'final-model.json') == config['final_model_sha256']
    write_json(out/'complete.json', {'status': 'EXECUTED', 'paired_trajectories': len(pairs), 'training_closed': True})


if __name__ == '__main__':
    main()
