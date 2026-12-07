"""Apply the frozen learned weight policy to current observable state."""
import time

import numpy as np
import torch

from ocamo.full_method import core
from phase_ii.line_a.descriptors import conservative_certificate, physical_descriptors
from phase_ii.line_b.derivatives import feature_derivatives
from phase_iii.diagnostics import descriptors
from phase_iii.geometry import signed_matrix
from phase_iii.networks import weights
from phase_iii.teacher import Domain, mirror


def model_dynamic(track, models, data, norms, n3_step, conditional,edge_radius):
    t=track.track
    response=t.response
    def predictor(frame,theta,i,arm,*,capture_inputs=None):
        begin=time.perf_counter()
        points,vis,extra=frame.observable(theta,core.camera_points,core.project,edge_radius)
        x0=data.inputs(frame.static_x0,dynamic=extra)[0]
        from phase_ii.line_a.training import standardize
        if arm=="Conditional v1":
            x=standardize(x0,*conditional["normalization"])
            took=time.perf_counter()-begin
            start=time.perf_counter()
            with torch.no_grad():
                w=conditional["model"](x,torch.as_tensor([len(x)])).detach().numpy()
            return w,{"descriptor_s":took,"network_s":time.perf_counter()-start,
                      "solver_and_projection_s":0.,"visible_fraction":float(vis.mean())}
        physical=physical_descriptors(dict(frame.sensors,points_camera=points),
                                      conservative_certificate,b1_certificates=True)
        config, model=models[arm]
        modules = {"X0": x0, **physical}
        x = torch.from_numpy(descriptors(modules, config["input"], norms).astype("float32"))
        valid=None
        if config["domain"]=="Wv":
            k=frame.sensors["intrinsics"]; _,near=frame.tree.query(extra["pre_uv"][vis],k=10)
            _,g,h=feature_derivatives(points[vis],k,frame.tree.data[near])
            axes=np.tile(track.axes,(3,1))
            coeff=np.column_stack(((g@axes.T)/response.scale_a,
                                   np.einsum("ja,nab,jb->nj",axes,h,axes)/response.scale_c))
            obs=np.zeros(len(x),dtype=bool)
            obs[vis]=np.isfinite(coeff).all(1)&(np.linalg.norm(coeff,axis=1)>1e-8)
            valid=torch.from_numpy(obs)
        took=time.perf_counter()-begin
        start=time.perf_counter()
        with torch.no_grad(): raw=model(x)
        model_s=time.perf_counter()-start
        start=time.perf_counter()
        if arm=="N3":
            q=signed_matrix(raw.double().numpy(),response.radii,response.scale_a,response.scale_c)
            value,cert=mirror(q,Domain(np.zeros(len(x),dtype=bool)),16,n3_step)
        else:
            with torch.no_grad():
                value=weights(raw,valid,beta=.5 if valid is not None else 0.,
                              temperature=config["temperature"]).numpy()
            cert=None
        if capture_inputs is not None:
            capture_inputs(i, modules, x.numpy(), vis)
        shift=float(np.nanmean(np.abs(x0-frame.reference_x0))) if hasattr(frame,"reference_x0") else None
        return value,{"descriptor_s":took,"network_s":model_s,"solver_and_projection_s":time.perf_counter()-start,
                      "visible_fraction":float(vis.mean()),"x0_dynamic_mean_abs_shift":shift,"solver":cert}
    return predictor


