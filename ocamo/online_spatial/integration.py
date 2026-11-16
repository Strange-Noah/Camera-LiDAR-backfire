"""Six independent frozen OCaMo trackers and token-specific BEVFusion geometry."""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from ocamo.full_method.core import PaperTracker, exp_rotation, loss, camera_points, project, rotation_error

CHANNELS=('CAM_FRONT','CAM_FRONT_RIGHT','CAM_FRONT_LEFT','CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT')


def read_original(path, expected_sha256, expected_condition_id):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_sha256:
        raise ValueError('Original spatial manifest byte identity mismatch')
    manifest=json.loads(raw);body=manifest['condition']
    canonical=json.dumps(body,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    if hashlib.sha256(canonical).hexdigest()!=expected_condition_id or manifest['condition_id']!=expected_condition_id:
        raise ValueError('Original spatial condition identity mismatch')
    if set(body['cameras'])!=set(CHANNELS):raise ValueError('Six original camera matrices required')
    for camera in CHANNELS:
        q=np.asarray(body['cameras'][camera]['Q'])
        if q.shape!=(3,3) or not np.allclose(q.T@q,np.eye(3),atol=1e-10) or not np.isclose(np.linalg.det(q),1):raise ValueError('Invalid saved rotation')
    # Never call the random perturbation generator here.
    return manifest


def compose(clean, q, theta):
    result=np.array(clean,dtype=np.float64,copy=True)
    result[:3,:3]=result[:3,:3]@q@exp_rotation(theta)
    return result


def corrected_geometry(clean, channels, cameras, states, original_inject):
    """Use original injector once; zero corrections preserve its exact bytes."""
    if len(channels)!=6 or set(channels)!=set(CHANNELS) or set(states)!=set(CHANNELS):raise ValueError('Incomplete six-camera state')
    changed,trace=original_inject(clean,channels,cameras)
    for index,camera in enumerate(channels):
        state=states[camera];theta=np.asarray(state['theta'],float)
        if theta.shape!=(3,) or not np.isfinite(theta).all():raise ValueError('Invalid correction')
        expected=compose(clean['camera2lidar'][index],np.asarray(cameras[camera]['Q']),theta)
        if 'corrected_camera2lidar' in state and not np.allclose(expected,state['corrected_camera2lidar'],rtol=0,atol=1e-6):raise ValueError('CPU trajectory/inference geometry mismatch')
        if np.array_equal(theta,np.zeros(3)):continue
        inverse=np.linalg.inv(expected)
        for key,value in [('camera2lidar',expected),('lidar2camera',inverse),('lidar2image',np.asarray(clean['camera_intrinsics'][index])@inverse)]:
            changed[key][index]=value.astype(np.asarray(clean[key][index]).dtype)
    return changed,trace


class SixCameraOnline:
    """One instance per scene/condition; no shared optimizer state or preselection."""
    def __init__(self, scene, cameras):
        if set(cameras)!=set(CHANNELS):raise ValueError('Six original perturbations required')
        self.scene=scene;self.cameras=copy.deepcopy(cameras)
        self.trackers={c:PaperTracker() for c in CHANNELS}
        self.last_timestamp=None;self.index=0

    def observe(self, sample_token, timestamp, frames):
        if set(frames)!=set(CHANNELS):raise ValueError('Missing camera observation; do not substitute another view')
        if self.last_timestamp is not None and timestamp<=self.last_timestamp:raise ValueError('Nonchronological scene observations')
        self.last_timestamp=timestamp;self.index+=1;states={}
        for camera in CHANNELS:
            frame=frames[camera];tracker=self.trackers[camera]
            q=np.asarray(self.cameras[camera]['Q'],float)
            nominal=compose(frame['lc'],q,np.zeros(3))
            if frame.get('invalid_reason'):
                step={'status':frame['invalid_reason']}
            else:
                def objective(theta):return loss(frame['tree'],frame['corners'],nominal,frame['k'],frame['shape'],theta)
                step=tracker.update(objective)
            corrected=nominal.copy();corrected[:3,:3]=nominal[:3,:3]@exp_rotation(tracker.theta)
            optimizer={key:(value.tolist() if isinstance(value,np.ndarray) else value) for key,value in vars(tracker).items()}
            states[camera]={'scene':self.scene,'sample_token':sample_token,'camera':camera,'observation_index':self.index,
                'timestamp':timestamp,'camera_timestamp':frame.get('camera_timestamp',timestamp),
                'theta':tracker.theta.tolist(),'injected_Q':q.tolist(),'perturbed_camera2lidar':nominal.tolist(),
                'corrected_camera2lidar':corrected.tolist(),'initial_error_degrees':float(np.rad2deg(rotation_error(q))),
                'residual_error_degrees':float(np.rad2deg(rotation_error(q@exp_rotation(tracker.theta)))),
                'valid_update':step['status']=='UPDATED','status':step['status'],'updates':tracker.updates,'optimizer':optimizer,
                'prediction_reference':sample_token,
                'visible_lidar_corners':int(project(camera_points(frame['corners'],nominal,tracker.theta),frame['k'],frame['shape'][1],frame['shape'][0])[1].sum()),
                'lidar_corner_count':len(frame['corners'])}
        return states


def wrap_online_dataset(dataset, cameras, states_by_token, original_inject, trace_callback=None):
    """Frame-specific state is inserted before the unchanged upstream transforms."""
    original=dataset.__class__
    class OnlineDataset(original):
        def get_data_info(self,index):
            info=self.data_infos[index];token=info['token'];channels=list(info['cams'])
            clean=super().get_data_info(index)
            for i,camera in enumerate(channels):
                if str(clean['image_paths'][i])!=str(info['cams'][camera]['data_path']):raise ValueError('Camera order mismatch')
            states=states_by_token[token]
            if any(s['sample_token']!=token for s in states.values()):raise ValueError('Calibration/prediction token mismatch')
            changed,_=corrected_geometry(clean,channels,cameras,states,original_inject)
            if trace_callback:
                trace_callback(token,[{'channel':c,'theta':states[c]['theta'],'camera2lidar':np.asarray(changed['camera2lidar'][i]).tolist(),'lidar2camera':np.asarray(changed['lidar2camera'][i]).tolist(),'lidar2image':np.asarray(changed['lidar2image'][i]).tolist()} for i,c in enumerate(channels)])
            return changed
    dataset.__class__=OnlineDataset
    return dataset
