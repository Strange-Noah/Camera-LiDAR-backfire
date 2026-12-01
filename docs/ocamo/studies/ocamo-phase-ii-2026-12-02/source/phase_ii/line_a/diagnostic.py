"""Compare fixed and dynamic descriptors using the same original causal tracker."""
from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree

from .descriptors import conservative_certificate, physical_descriptors
from .online import ObservedFrame, online_trace


def at_online_estimates(archive, specification, metadata, aligned_track, core, frozen_data,
                        input_fields, edge_radius):
    geometry, _ = archive.geometry(specification, metadata)
    entries, x0_rows = {name: [] for name in ("XS", "XJ", "XV")}, []
    def stream():
        for i, (pose, intrinsic, size, _) in enumerate(geometry):
            packet = archive.packet(specification, i, keys=(*input_fields, "image_edge_xy"))
            edges = packet["image_edge_xy"]
            predictors = {field: packet[field] for field in input_fields}
            yield ObservedFrame(specification.tokens[i], predictors,
                                {"intrinsics": intrinsic, "image_size": size, "image_edges": edges},
                                pose, packet["xyz"], cKDTree(edges))

    def capture(frame, correction, prior):
        points, visible, dynamic = frame.observable(correction, core.camera_points, core.project, edge_radius)
        columns = frozen_data.inputs(frame.static_x0, dynamic=dynamic)[0]
        modules = physical_descriptors(dict(frame.sensors, points_camera=points),
                                       conservative_certificate, b1_certificates=True)
        for name in entries:
            entries[name].append(modules[name])
        x0_rows.append(columns)
        changed = np.mean(dynamic["pre_visibility"] != frame.static_x0["pre_visibility"][0])
        return np.ones(len(points)), None, {"visible_status_changes": float(changed),
                                            "visible_fraction": float(visible.mean())}

    trace = online_trace(stream(), specification.scene, core, capture)
    updated = replace(aligned_track, x0=np.concatenate(x0_rows),
                      modules={name: np.concatenate(rows) for name, rows in entries.items()})
    return updated.verify(), trace
