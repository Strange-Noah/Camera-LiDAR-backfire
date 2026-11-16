"""One focused CPU geometry/state integration check; not detector inference."""
import importlib
import json
import sys
import types
from pathlib import Path
import numpy as np
from ocamo.full_method.core import exp_rotation
from ocamo.online_spatial.integration import CHANNELS, corrected_geometry, SixCameraOnline


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--frozen-spatial',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    namespace=types.ModuleType('frozen_spatial');namespace.__path__=[str(a.frozen_spatial)]
    sys.modules['frozen_spatial']=namespace
    inject=importlib.import_module('frozen_spatial.geometry_dataset').inject_geometry
    clean={k:[] for k in ['camera2lidar','lidar2camera','lidar2image','camera_intrinsics']};cameras={};zero={};inverse={};theta={}
    for i,c in enumerate(CHANNELS):
        t=np.eye(4);t[:3,:3]=exp_rotation(np.array([.1*i,.02,-.03]));t[:3,3]=[i,.3,-.1]
        k=np.eye(4);k[0,0]=1000;k[1,1]=999
        v=np.array([.01*(i+1),-.02,.005]);q=exp_rotation(v)
        cameras[c]={'Q':q.tolist(),'sigma_R_degrees_per_axis':1}
        for key,value in [('camera2lidar',t),('lidar2camera',np.linalg.inv(t)),('lidar2image',k@np.linalg.inv(t)),('camera_intrinsics',k)]:clean[key].append(value)
        zero[c]={'theta':[0.,0.,0.]};inverse[c]={'theta':(-v).tolist()};theta[c]={'theta':[.002*(i+1),0.,0.]}
    reference,_=inject(clean,CHANNELS,cameras)
    got,_=corrected_geometry(clean,CHANNELS,cameras,zero,inject)
    assert all(np.array_equal(got[k][i],reference[k][i]) for k in clean for i in range(6))
    recovered,_=corrected_geometry(clean,CHANNELS,cameras,inverse,inject)
    assert all(np.allclose(recovered[k][i],clean[k][i],atol=1e-10) for k in clean for i in range(6))
    intermediate,_=corrected_geometry(clean,CHANNELS,cameras,theta,inject)
    for i,c in enumerate(CHANNELS):
        assert np.allclose(intermediate['camera2lidar'][i][:3,:3],reference['camera2lidar'][i][:3,:3]@exp_rotation(np.array(theta[c]['theta'])))
        assert np.array_equal(intermediate['camera2lidar'][i][:3,3],clean['camera2lidar'][i][:3,3])
    only=dict(zero);only[CHANNELS[2]]=theta[CHANNELS[2]]
    changed,_=corrected_geometry(clean,CHANNELS,cameras,only,inject)
    assert all(np.array_equal(changed['camera2lidar'][i],reference['camera2lidar'][i]) for i in [0,1,3,4,5])
    state=SixCameraOnline('scene-a',cameras);state.trackers[CHANNELS[0]].update(lambda x:float(np.dot(x,x)))
    assert all(state.trackers[c].accepted==0 for c in CHANNELS[1:])
    assert SixCameraOnline('scene-b',cameras).trackers[CHANNELS[0]].accepted==0
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps({'geometry':'PASS','zero_correction_byte_identity':'PASS','inverse_only_test_recovers_clean':'PASS','six_view_independence':'PASS','intermediate_right_composition':'PASS','translation_preserved':'PASS','tracker_scene_reset':'PASS','real_predictions':'NOT_EXECUTED; requires authorized GPU','real_six_camera_features':'NOT_EXECUTED; requires sensor access'},indent=2)+'\n')
    print(a.output)

if __name__=='__main__':main()
