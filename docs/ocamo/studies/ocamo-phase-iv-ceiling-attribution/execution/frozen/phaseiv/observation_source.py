"""Causal per-record source for Phase IV replay."""
import numpy as np
from scipy.spatial.transform import Rotation

from ocamo.full_method.core import project

from phase_ii.line_a.cloud import X0_FIELDS
from phase_ii.line_a.online import ObservedFrame
from phase_ii.line_b.exact import RAEE


def online_source(track, archive, item, *, before_open):
    """Build solely the requested observation; reference truth stays outside."""
    geometry = tuple(track.geometry)
    origin = geometry[0][3]
    timestamps = tuple(float((row[3]-origin)*1e-6) for row in geometry)
    evaluator = RAEE()  # shared exact scorer interface, no region precomputation

    def get(index):
        before_open(index)
        pose, intrinsics, size, observation_micros = geometry[index]
        keys = tuple(dict.fromkeys((*X0_FIELDS, "xyz", "image_edge_xy", "feature_id")))
        packet = archive.packet(item, index, keys=keys)
        np.testing.assert_array_equal(packet["feature_id"], track.track.feature_ids[index])
        points = (packet["xyz"] - pose[:3, 3]) @ pose[:3, :3]
        # Prepare the current observation with neutral mass without fetching Oracle weights.
        prepared = evaluator.prepare_frame(points, intrinsics, packet["image_edge_xy"], size,
                                           np.ones(len(points)), packet["feature_id"])
        sensed = ObservedFrame(item.tokens[index], {name: packet[name] for name in X0_FIELDS},
                               dict(intrinsics=intrinsics, image_size=size, image_edges=packet["image_edge_xy"]),
                               pose, packet["xyz"], prepared.tree)
        sensed.observation_micros = observation_micros
        return sensed, prepared

    return timestamps, get


def exact_original_loss(frame, theta):
    coordinates = Rotation.from_rotvec(theta).inv().apply(frame.points)
    image, visible = project(coordinates, frame.intrinsic, *frame.image_size)
    distances = frame.tree.query(image[visible], k=10)[0]
    return -float(frame.weights[visible] @ np.exp(-distances*distances/162).sum(axis=1))
