"""Causal Line A evaluations using the unchanged seven-query PaperTracker."""
from dataclasses import dataclass
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch

from .descriptors import History, physical_descriptors, conservative_certificate
from .training import MODULES, standardize
from .responses import validate_weights


@dataclass
class ObservedFrame:
    token: str
    static_x0: np.ndarray
    sensors: dict
    pose: np.ndarray
    point_xyz: np.ndarray
    tree: cKDTree

    def observable(self, theta, camera_points, project, edge_radius):
        p = camera_points(self.point_xyz,self.pose,theta)
        width,height = self.sensors["image_size"]
        uv, visible = project(p,self.sensors["intrinsics"],width,height)
        ds = np.full((len(p), 10),np.nan)
        ds[visible], ids = self.tree.query(uv[visible],k=10)
        count = np.full(len(p),-1)
        count[visible] = self.tree.query_ball_point(uv[visible],edge_radius,return_length=True)
        direction, consistency, border = np.full((len(p),2),np.nan),np.full(len(p),np.nan),np.full(len(p),np.nan)
        neighbors = self.tree.data[ids]
        neighbors -= neighbors.mean(axis=1,keepdims=True)
        eigen,basis = np.linalg.eigh(np.einsum("nki,nkj->nij",neighbors,neighbors))
        strength = np.divide(eigen[:,1]-eigen[:,0],eigen[:,1],out=np.zeros(len(eigen)),where=eigen[:,1]>1e-12)
        direction[visible] = np.where(((eigen[:,1]>1e-12)&(strength>1e-4))[:,None],basis[:,:,1],np.nan)
        consistency[visible] = strength
        u,v = uv[visible].T
        border[visible] = np.minimum.reduce((u,v,width-1-u,height-1-v))
        return p, visible, dict(pre_visibility=np.where(visible,2,np.where(p[:,2]>0,1,0)),
                                pre_edge_distance=ds,pre_edge_count=count,pre_edge_direction=direction,
                                pre_edge_direction_consistency=consistency,pre_border_distance=border,
                                pre_uv=np.where(visible[:,None],uv,np.nan))

    def feature_terms(self, theta, camera_points, project):
        points = camera_points(self.point_xyz,self.pose,theta)
        xy, visible = project(points,self.sensors["intrinsics"],*self.sensors["image_size"])
        terms = np.zeros(len(points))
        ds, _ = self.tree.query(xy[visible],k=10)
        terms[visible] = -np.exp(-ds**2/162).sum(1)
        return terms


def online_trace(frames, scene, core, weight_predictor, fixed_descriptors=False, history_mode=None):
    """Advance one frame at a time. The weight callback receives only the current frame and prior state."""
    history = None if history_mode is None else History(history_mode,11)
    tracker = core.PaperTracker()
    trace = []
    for i, frame in enumerate(frames):
        if i >= 40:
            raise ValueError("online protocol allows only 40 observations")
        before = tracker.theta.copy()
        theta = np.zeros(3) if fixed_descriptors else before.copy()
        prior = None if history is None else history.prior(scene,i,before)
        started = time.perf_counter()
        weights, state, details = weight_predictor(frame,theta,prior)
        count = len(frame.point_xyz)
        validate_weights(weights,np.asarray([count]))
        elapsed = time.perf_counter()-started
        work = 0

        def value(x):
            nonlocal work
            if work == 7:
                raise RuntimeError("tracker exceeded seven single-frame evaluations")
            work += 1
            return float(weights @ frame.feature_terms(x,core.camera_points,core.project))

        status = tracker.update(value)
        if history is not None:
            history.complete(scene,i,before,state)
        trace.append(dict(token=frame.token,observation=i+1,theta=tracker.theta.tolist(),
                          theta_before=before.tolist(), tracker_status=status if isinstance(status,str) else str(status),
                          logical_frame_requests=work,physical_frame_evaluations=work,
                          descriptors_and_prediction_seconds=elapsed,**details))
    if len(trace) != 40:
        raise ValueError("online protocol requires all 40 observed frames")
    return trace


def descriptor_predictor(model, frozen_data, scales, descriptor, core, edge_radius):
    """Build dynamic or fixed inputs without passing any label fields to the model."""
    def predict(frame, theta, prior):
        points, visible, dynamic = frame.observable(theta,core.camera_points,core.project,edge_radius)
        x0 = frozen_data.inputs(frame.static_x0,dynamic=dynamic)[0]
        values = [standardize(x0,*scales["X0"])]
        module = None
        state = None
        if descriptor != "X0":
            module = physical_descriptors(dict(frame.sensors,points_camera=points),conservative_certificate,b1_certificates=True)
            deriv = module["XJ"][:,6:]
            state = np.r_[np.where(np.isfinite(deriv),deriv,0).mean(0),visible.mean(),
                          np.isfinite(deriv[:,0]).mean()]
            if prior is not None:
                module["XV"] = np.column_stack((module["XV"],np.tile(prior,(len(x0),1))))
            for key in MODULES:
                x = standardize(module[key],*scales[key])
                values.append(torch.zeros_like(x) if descriptor in (f"Xnew-{key}","X0-matched") else x)
        inputs = torch.cat(values,dim=1)
        fixed = frozen_data.inputs(frame.static_x0)[0]
        fixed_std = standardize(fixed,*scales["X0"])
        shift = float(torch.mean(torch.abs(values[0]-fixed_std)))
        with torch.no_grad():
            w = model(inputs,torch.tensor([len(x0)])).detach().numpy()
        return w,state,dict(x0_normalized_shift=shift,
                            visible_fraction=float(visible.mean()),
                            visible_status_changes=float(np.mean(dynamic["pre_visibility"]!=frame.static_x0["pre_visibility"][0])))

    return predict


def measured_so3(trace, truth):
    """Call offline, after the complete causal trace is immutable."""
    reference = Rotation.from_rotvec(truth)
    return [dict(row, so3_degrees=float(np.rad2deg((Rotation.from_rotvec(row["theta"]).inv()*reference).magnitude())))
            for row in trace]
