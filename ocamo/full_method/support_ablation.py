"""Paired support ablation with frozen OCaMo preprocessing and Gaussian loss."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from core import PaperTracker, camera_points, classify_final, exp_rotation, loss, project, rotation_error
from data import load_inventory, perturbation
from run import prepare, write_json


STRATEGIES = ('dynamic', 'fixed_runtime', 'clean_oracle')
GRID = np.deg2rad(np.array(list(product([-1., -.5, 0., .5, 1.], repeat=3))))
RADIUS = np.max(np.linalg.norm(GRID, axis=1))


def conservative_mask(points, k, shape):
    """Sufficient bound for staying inside all five frustum planes on the grid."""
    height, width = shape
    normals = np.array([k[0], width*k[2]-k[0], k[1], height*k[2]-k[1], [0, 0, 1]])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    motion = 2*np.sin(RADIUS/2)*np.linalg.norm(points, axis=1)
    return np.all(points @ normals.T > motion[:, None], axis=1)


def measure(frame, corrupt, theta, mask=None):
    corners = frame['corners']
    if mask is not None:
        corners = corners[mask]
    height, width = frame['shape']
    uv, visible = project(camera_points(corners, corrupt, theta), frame['k'], width, height)
    if mask is None:
        uv = uv[visible]
        corners = corners[visible]
    if not len(corners):
        return {'loss': None, 'count': 0, 'fraction': 0., 'mean_per_corner': None,
                'median_range_m': None, 'outside_candidate_fov': 0}
    # Fixed identities still contribute outside the image in the oracle arm.
    # With these small corrections and the calibrated front-camera FoV all
    # clean-visible points remain in front. Fail explicitly if that assumption breaks.
    if not np.isfinite(uv).all():
        raise ValueError('Fixed support has a point behind the camera')
    distance, _ = frame['tree'].query(uv, k=10)
    loss = float(-np.exp(-distance**2/162).sum())
    return {'loss': loss, 'count': len(corners), 'fraction': len(corners)/len(frame['corners']),
            'mean_per_corner': loss/len(corners),
            'median_range_m': float(np.median(np.linalg.norm(corners, axis=1))),
            'outside_candidate_fov': int((~visible).sum()) if mask is not None else 0}


def supports(frame, omega):
    clean = frame['lc']
    corrupt = clean.copy()
    corrupt[:3, :3] = clean[:3, :3] @ exp_rotation(omega)
    height, width = frame['shape']
    nominal = camera_points(frame['corners'], corrupt, np.zeros(3))
    fixed = conservative_mask(nominal, frame['k'], frame['shape'])
    _, oracle = project(camera_points(frame['corners'], clean, np.zeros(3)), frame['k'], width, height)
    return corrupt, fixed, oracle, nominal


def analyze(frame, omega):
    corrupt, fixed, oracle, nominal = supports(frame, omega)
    height, width = frame['shape']
    assert np.max(np.abs(omega)) <= np.deg2rad(1.)
    _, nominal_visible = project(nominal, frame['k'], width, height)
    union = (nominal_visible | oracle).sum()
    result = {}
    for strategy, mask in zip(STRATEGIES, (None, fixed, oracle)):
        zero, correct = [measure(frame, corrupt, theta, mask) for theta in (np.zeros(3), -omega)]
        values = [measure(frame, corrupt, theta, mask) for theta in GRID]
        if strategy == 'fixed_runtime':
            assert all(row['outside_candidate_fov'] == 0 for row in [zero, correct, *values])
        eligible = [i for i, row in enumerate(values) if row['loss'] is not None]
        best = min(eligible, key=lambda i: values[i]['loss']) if eligible else None
        result[strategy] = {
            'zero': zero, 'correct': correct,
            'correct_preferred': correct['loss'] < zero['loss'] if zero['count'] and correct['count'] else None,
            'correct_preferred_per_corner': correct['mean_per_corner'] < zero['mean_per_corner']
            if zero['count'] and correct['count'] else None,
            'best_grid_degrees': np.rad2deg(GRID[best]).tolist() if best is not None else None,
            'best_grid_so3_error_degrees': float(np.rad2deg(rotation_error(
                exp_rotation(omega) @ exp_rotation(GRID[best])))) if best is not None else None,
            'best_grid_count': values[best]['count'] if best is not None else None,
            'grid': values,
        }
    result['dynamic']['nominal_clean_jaccard'] = (
        float((nominal_visible & oracle).sum()/union) if union else None)
    result['fixed_runtime']['retained_fraction_of_nominal'] = (
        float(fixed.sum()/nominal_visible.sum()) if nominal_visible.any() else None)
    return result


def online(scene, observations, root):
    states = {(seed, sign, strategy): PaperTracker()
              for seed in (0, 1) for sign in (-1, 1) for strategy in STRATEGIES}
    histories = {key: [] for key in states}
    stopped = set()
    for obs in observations:
        frame = prepare(root, obs)
        for seed in (0, 1):
            for sign in (-1, 1):
                omega = sign*perturbation(scene, seed)
                corrupt, fixed, oracle, _ = supports(frame, omega)
                for strategy, mask in zip(STRATEGIES, (None, fixed, oracle)):
                    key = seed, sign, strategy
                    if key in stopped:
                        continue
                    tracker = states[key]

                    def objective(theta):
                        if mask is not None and np.linalg.norm(theta) > RADIUS:
                            raise ValueError('OUTSIDE_FIXED_SUPPORT_RANGE')
                        if mask is None:
                            return loss(frame['tree'], frame['corners'], corrupt,
                                        frame['k'], frame['shape'], theta)
                        return measure(frame, corrupt, theta, mask)['loss']

                    try:
                        if mask is not None and not mask.any():
                            raise ValueError('EMPTY_FIXED_SUPPORT')
                        step = tracker.update(objective)
                    except ValueError as exc:
                        if str(exc) not in ('OUTSIDE_FIXED_SUPPORT_RANGE', 'EMPTY_FIXED_SUPPORT',
                                            'Fixed support has a point behind the camera'):
                            raise
                        stopped.add(key)
                        histories[key].append({'status': str(exc), 'timestamp': obs['camera']['timestamp']})
                        continue
                    residual = rotation_error(exp_rotation(omega) @ exp_rotation(tracker.theta))
                    histories[key].append({'status': step['status'], 'timestamp': obs['camera']['timestamp'],
                                           'residual_degrees': float(np.rad2deg(residual))})
    rows = []
    for key, history in histories.items():
        seed, sign, strategy = key
        initial = float(np.rad2deg(np.linalg.norm(perturbation(scene, seed))))
        final = history[-1]['residual_degrees'] if key not in stopped else None
        updates = states[key].updates
        rows.append({'scene': scene, 'seed': seed, 'sign': sign, 'strategy': strategy,
                     'initial_degrees': initial, 'final_degrees': final, 'valid_updates': updates,
                     'outcome': classify_final(initial, final, updates) if final is not None else 'INCOMPLETE',
                     'history': history})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataroot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    inventory = load_inventory(args.dataroot)
    rows = []
    online_rows = []
    for scene in inventory['populations']['evaluation_previous'][1:3]:
        observations = inventory['scenes'][scene]['keyframes']['paired']
        for index in (0, 19, 39):
            frame = prepare(args.dataroot, observations[index])
            for seed in (0, 1):
                for sign in (-1, 1):
                    omega = sign*perturbation(scene, seed)
                    rows.append({'scene': scene, 'index': index, 'seed': seed, 'sign': sign,
                                 'omega_degrees': np.rad2deg(omega).tolist(),
                                 'results': analyze(frame, omega)})
        online_rows.extend(online(scene, observations, args.dataroot))
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/'support.json', {'grid_degrees': np.rad2deg(GRID).tolist(), 'pairs': rows,
                                                   'online': online_rows})


if __name__ == '__main__':
    main()
