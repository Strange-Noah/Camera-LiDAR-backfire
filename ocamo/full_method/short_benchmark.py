"""Shared 40-observation fixed-error benchmark for existing CARLA/nuScenes data."""
import argparse
import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from core import PaperTracker, exp_rotation, loss, quality_features, rotation_error, classify_final
from data import perturbation
from preselection import scores
from run import prepare, write_json

SIGMAS = (0.5, 1., 2., 3., 4., 5.)
BANDS = (0.1, 0.25, 0.5, 1.)


def protocol(inventory):
    populations = inventory['populations']
    development = populations['evaluation_previous']
    final = populations['evaluation_heldout']
    if set(development) & set(final):
        raise ValueError('Development/final overlap')
    return {'frames': 40, 'development': development, 'final': final,
            'seeds': [0, 1], 'sigmas_degrees_per_axis': SIGMAS,
            'residual_bands_degrees': BANDS, 'camera': 'CAM_FRONT',
            'carla_frames': list(range(1, 41)),
            'geometry': 'corrupted C2L R=clean R @ Exp(omega); C2L translation fixed',
            'ratio': 'final/initial; lower is better',
            'historical_exposure': 'Both nuScenes groups appeared in prior work; no new untouched-test claim'}


def carla_frame(upstream, index):
    import cv2
    from scipy.io import loadmat
    from scipy.spatial import KDTree
    from matplotlib import pyplot as plt
    sys.path.insert(0, str(upstream/'python/inference'))
    from include.feature_extraction import get_corners
    from include.kernel_correlation import K, T_lid2cam
    folder = upstream/'example/carla_example'
    image = plt.imread(folder/f'{index:03d}.jpg')
    edges = cv2.Canny(image, 50, 100)
    y, x = np.where(edges)
    keep = y > image.shape[0]/3
    corners = get_corners(loadmat(folder/f'{index:03d}.mat')['points'])[:, :3]
    return {'corners': corners, 'tree': KDTree(np.column_stack([x[keep],y[keep]])),
            'lc': np.linalg.inv(T_lid2cam), 'k': K, 'shape': image.shape[:2]}


def tracker_for(dataset, upstream, objective):
    if dataset != 'carla':
        return PaperTracker(), lambda: None
    sys.path.insert(0, str(upstream/'python/inference'))
    import include.SGDSchaul as official
    original = official.estimate_kernel_correlation
    official.estimate_kernel_correlation = lambda tree, points, theta, sigma, k: objective(theta)
    tracker = official.SGDSchaul(np.array([0,1,2]))
    return tracker, lambda: setattr(official, 'estimate_kernel_correlation', original)


def trajectory(frames, scene, seed, sigma, model, dataset, upstream):
    omega = perturbation(scene, seed, sigma)
    initial = float(np.rad2deg(np.linalg.norm(omega)))
    state = {'frame': None, 'corrupt': None}
    def objective(theta):
        frame = state['frame']
        return loss(frame['tree'],frame['corners'],state['corrupt'],frame['k'],frame['shape'],theta)
    tracker, restore = tracker_for(dataset, upstream, objective)
    accepted = updates = 0
    history = []
    try:
        for index, frame in enumerate(frames):
            corrupt = frame['lc'].copy()
            corrupt[:3,:3] = corrupt[:3,:3] @ exp_rotation(omega)
            state.update(frame=frame,corrupt=corrupt)
            admit = True
            if model is not None:
                vector = quality_features(frame['corners'],corrupt,frame['k'],frame['edges'])
                admit = float(scores(model,vector[None])[0]) >= model['threshold']
            if admit:
                accepted += 1
                if dataset == 'carla':
                    tracker.update(None,None)
                    theta = tracker.theta_
                    updates += int(accepted > 10)
                else:
                    step = tracker.update(objective)
                    theta = tracker.theta
                    updates += int(step['status']=='UPDATED')
            else:
                theta = tracker.theta
            if not np.isfinite(theta).all():
                raise FloatingPointError('Nonfinite tracker state')
            residual = float(np.rad2deg(rotation_error(exp_rotation(omega) @ exp_rotation(theta))))
            history.append({'index':index,'residual_degrees':residual,'accepted':admit,
                            'accepted_count':accepted,'updates':updates,
                            'seconds':frame.get('seconds')})
    finally:
        restore()
    final = history[-1]['residual_degrees']
    return {'scene':scene,'seed':seed,'sigma':sigma,'omega_radians':omega.tolist(),
            'initial_degrees':initial,'final_degrees':final,'recovery_ratio':final/initial,
            'absolute_reduction_degrees':initial-final,'relative_reduction':1-final/initial,
            'outcome':classify_final(initial,final,updates),'accepted':accepted,'updates':updates,
            'residual_bands':{str(b):final<=b for b in BANDS},'history':history}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dataset',choices=['carla','nuscenes'])
    p.add_argument('--dataroot',type=Path)
    p.add_argument('--upstream',type=Path)
    p.add_argument('--model',type=Path)
    p.add_argument('--phase',choices=['checkpoint','comparison','noise'],default='comparison')
    p.add_argument('--split',choices=['development','final'],default='development')
    a=p.parse_args()
    inventory=json.loads(a.inventory.read_text())
    frozen=protocol(inventory)
    a.output.mkdir(parents=True,exist_ok=False)
    write_json(a.output/'protocol.json',frozen)
    if a.dataset is None:
        return
    if a.dataset=='carla' and (a.upstream is None or a.model):
        p.error('CARLA requires upstream and uses the official core without a preselector')
    if a.dataset=='nuscenes' and a.dataroot is None:
        p.error('nuScenes requires dataroot')
    model=json.loads(a.model.read_text()) if a.model else None
    rows=[]
    for scene in frozen[a.split]:
        if a.dataset=='carla':
            frames=[carla_frame(a.upstream,i) for i in frozen['carla_frames']]
        else:
            observations=inventory['scenes'][scene]['keyframes']['paired'][:40]
            if len(observations)!=40:
                raise ValueError('Frozen sequence does not contain 40 genuine observations')
            frames=[prepare(a.dataroot,r) for r in observations]
            first=observations[0]['camera']['timestamp']
            for frame,obs in zip(frames,observations):
                frame['seconds']=(obs['camera']['timestamp']-first)/1e6
        for sigma in SIGMAS if a.phase=='noise' else (0.5,):
            for seed in frozen['seeds']:
                rows.append(trajectory(frames,scene,seed,sigma,model,a.dataset,a.upstream))
                write_json(a.output/'results.json',{'dataset':a.dataset,'split':a.split,
                    'preselection':bool(model),'phase':a.phase,'sequences':rows,
                    'carla_sensor_population':'same first40 frames reused across paired perturbations'})
                print(a.dataset,scene,seed,sigma,rows[-1]['final_degrees'],flush=True)


if __name__=='__main__':
    main()
