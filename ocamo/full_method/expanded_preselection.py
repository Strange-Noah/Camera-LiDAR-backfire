"""Audit actual keyframes, then train/evaluate after the support ablation."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from core import automatic_label, camera_points, exp_rotation, loss, quality_features, rigid
from data import perturbation
from preselection_study import study
from run import evaluate, prepare, write_json
from support_ablation import RADIUS, STRATEGIES, conservative_mask, measure


def table_rows(path):
    """Stream a JSON array in bounded chunks, including compact dataset tables."""
    decoder = json.JSONDecoder()
    with path.open() as stream:
        buffer = stream.read(65536).lstrip()
        if not buffer.startswith('['):
            raise ValueError(f'Expected a JSON array in {path}')
        buffer = buffer[1:]
        while True:
            if len(buffer) < 65536:
                buffer += stream.read(65536)
            buffer = buffer.lstrip()
            if buffer.startswith(','):
                buffer = buffer[1:].lstrip()
            if buffer.startswith(']'):
                return
            while True:
                try:
                    row, end = decoder.raw_decode(buffer)
                    break
                except json.JSONDecodeError:
                    chunk = stream.read(65536)
                    if not chunk:
                        raise
                    buffer += chunk
            yield row
            buffer = buffer[end:]


def available_keyframes(roots, frozen):
    """Use real same-sample sensor pairs. Deduplicate scenes/samples across roots."""
    pairs = defaultdict(dict)
    descriptions = {}
    for root in roots:
        metadata = root/'v1.0-trainval'

        def read(table):
            return table_rows(metadata/f'{table}.json')

        if not (metadata/'sample.json').is_file():
            continue
        if (metadata/'scene.json').is_file():
            descriptions.update({r['token']: r.get('description', '') for r in read('scene')})
        scenes = {s['token']: s['scene_token'] for s in read('sample')
                  if s['scene_token'] not in frozen}
        sensors = {r['token']: r['channel'] for r in read('sensor')}
        cal = {r['token']: r for r in read('calibrated_sensor')}
        observations = defaultdict(dict)
        for row in read('sample_data'):
            if not row['is_key_frame'] or row['sample_token'] not in scenes:
                continue
            channel = sensors[cal[row['calibrated_sensor_token']]['sensor_token']]
            if channel in ('CAM_FRONT', 'LIDAR_TOP') and (root/row['filename']).is_file():
                observations[row['sample_token']][channel] = row
        print('INVENTORY', root, 'samples_with_files', len(observations), flush=True)
        complete = {sample: (rows['CAM_FRONT'], rows['LIDAR_TOP'])
                    for sample, rows in observations.items() if len(rows) == 2}
        pose_ids = {r['ego_pose_token'] for pair in complete.values() for r in pair}
        poses = {r['token']: rigid(r) for r in read('ego_pose') if r['token'] in pose_ids}
        for sample, (cam, lid) in complete.items():
            if abs(cam['timestamp']-lid['timestamp']) > 60000:
                continue
            camera_cal = cal[cam['calibrated_sensor_token']]
            wc = poses[cam['ego_pose_token']] @ rigid(camera_cal)
            wl = poses[lid['ego_pose_token']] @ rigid(cal[lid['calibrated_sensor_token']])
            pairs[scenes[sample]].setdefault(sample, {
                'root': root, 'camera': cam, 'lidar': lid,
                'camera_to_lidar': np.linalg.inv(wl) @ wc,
                'intrinsics': camera_cal['camera_intrinsic'],
            })
    return {scene: sorted(rows.values(), key=lambda r: r['camera']['timestamp'])
            for scene, rows in pairs.items()}, descriptions


def labeled(scene, observations):
    for obs in observations:
        frame = prepare(obs['root'], obs)
        k, corners, edges, lc = (frame[key] for key in ('k', 'corners', 'edges', 'lc'))
        label, minima = automatic_label(lambda theta: loss(
            frame['tree'], corners, lc, k, frame['shape'], theta))
        row = {'scene': scene, 'camera_token': obs['camera']['token'],
               'features': quality_features(corners, lc, k, edges).tolist(),
               'label': label, 'minima_radians': minima}
        row['endpoint_margin'] = {}
        for name, sign in [('runtime_plus', 1), ('runtime_minus', -1)]:
            corrupt = lc.copy()
            corrupt[:3, :3] = lc[:3, :3] @ exp_rotation(sign*perturbation(scene, 0))
            row[name] = quality_features(corners, corrupt, k, edges).tolist()
            zero_loss = loss(frame['tree'], corners, corrupt, k, frame['shape'], np.zeros(3))
            clean_loss = loss(frame['tree'], corners, lc, k, frame['shape'], np.zeros(3))
            row['endpoint_margin'][name] = zero_loss-clean_loss
        yield row


def fixed_objective(frame, corrupt):
    nominal = camera_points(frame['corners'], corrupt, np.zeros(3))
    mask = conservative_mask(nominal, frame['k'], frame['shape'])

    def objective(theta):
        if not mask.any() or np.linalg.norm(theta) > RADIUS:
            raise ValueError('Fixed-support online probe has empty support or is outside the certified range')
        return measure(frame, corrupt, theta, mask)['loss']

    return objective


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--roots', type=Path, nargs='+', required=True)
    p.add_argument('--frozen-inventory', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--support-results', type=Path)
    p.add_argument('--online-support', choices=['dynamic', 'fixed_runtime'], default='dynamic')
    p.add_argument('--audit-only', action='store_true')
    args = p.parse_args()
    inventory = json.loads(args.frozen_inventory.read_text())
    frozen = inventory['populations']['evaluation_previous'] + inventory['populations']['evaluation_heldout']
    if not args.audit_only:
        if args.support_results is None:
            p.error('--support-results is required before training')
        support = json.loads(args.support_results.read_text())['pairs']
        if len(support) != 24 or any(set(row['results']) != set(STRATEGIES) for row in support):
            raise ValueError('Expected all 24 paired Stage 1 comparisons')
    observations, descriptions = available_keyframes(args.roots, frozen)
    scenes = sorted(scene for scene, rows in observations.items() if len(rows) >= 8)
    splits = {'train': [], 'validation': [], 'test': []}
    for i, scene in enumerate(scenes):
        split = {0: 'validation', 1: 'test'}.get(i % 5, 'train')
        splits[split].append(scene)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/'audit.json', {
        'frozen_online_scenes': frozen, 'splits': splits,
        'scenes': {scene: {'paired_frames': len(rows), 'description': descriptions.get(scene),
                           'roots': sorted({str(r['root']) for r in rows})}
                   for scene, rows in observations.items()},
    })
    if args.audit_only:
        return
    if not all(splits.values()):
        raise ValueError('Insufficient scenes with paired files for three disjoint splits')
    records = {}
    for split, scene_ids in splits.items():
        records[split] = []
        for scene in scene_ids:
            rows = observations[scene]
            n = min(16, len(rows))
            sample = [rows[i] for i in np.linspace(0, len(rows)-1, n, dtype=int)]
            records[split].extend(labeled(scene, sample))
            print('LABELED', split, scene, len(records[split]), flush=True)
    write_json(args.output/'labels.json', records)
    result = study(records, frozen)
    write_json(args.output/'classifier.json', result)
    if result['model'] is None:
        raise ValueError('No two-class training subset')
    factory = fixed_objective if args.online_support == 'fixed_runtime' else None
    write_json(args.output/'online-config.json', {'support': args.online_support,
               'seeds': [0, 1], 'sigma_degrees_per_axis': .5, 'target_rejection': .4})
    evaluate(inventory, args.roots[0], result['model'], None, None, args.output,
             include_minimal=False, cadences=('keyframes',), objective_factory=factory)


if __name__ == '__main__':
    main()
