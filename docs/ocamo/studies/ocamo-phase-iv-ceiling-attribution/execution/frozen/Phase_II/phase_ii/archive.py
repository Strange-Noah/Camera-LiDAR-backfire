"""Bind the accepted oracle packet, calibration tar and nuScenes metadata."""
from __future__ import annotations

from hashlib import sha256
import gzip
import json
from pathlib import Path
import tarfile

import numpy as np
from scipy.spatial.transform import Rotation

from .common import PROTOCOL, file_digest

BASE = Path("/workspace/project-archives/2026-11-27-cloud-migration-v1")
METADATA = Path("/workspace/datasets/nuscenes/v1.0-trainval")
CLOUD_HASH = "f2d8a0f9412fc37fdd4d908bed45a53265e6c923015844aa31f8e42577a337ad"
EXPECTED_FILES = 18442
EXPECTED_BYTES = 45066652038


def read_json(path):
    return json.loads(Path(path).read_bytes())


class Archive:
    def __init__(self, root=BASE, metadata=METADATA):
        self.root = Path(root)
        self.metadata = Path(metadata)
        manifest = self.root / ".manifest.json"
        if file_digest(manifest) != CLOUD_HASH:
            raise ValueError("accepted cloud manifest hash mismatch")
        rows = read_json(manifest)
        receipt = read_json(self.root / ".complete.json")
        if (len(rows), sum(r["bytes"] for r in rows), receipt["manifest_sha256"]) != (
                EXPECTED_FILES, EXPECTED_BYTES, CLOUD_HASH):
            raise ValueError("cloud archive receipt does not match the fixed handoff")
        self.files = {r["path"]: r for r in rows}
        if len(self.files) != EXPECTED_FILES:
            raise ValueError("duplicate archive path")
        self.geometry_blocks = read_json(PROTOCOL / "ceiling_geometry_blocks.json")["blocks"]
        self.metadata_identity = read_json(PROTOCOL / "metadata.json")

    def checked(self, rel, rehash=True):
        path = self.root / rel
        record = self.files[rel]
        if path.stat().st_size != record["bytes"] or (rehash and file_digest(path) != record["sha256"]):
            raise ValueError(f"archive file verification failed: {rel}")
        return path

    @staticmethod
    def prefix(track):
        return f"oracle/archive/nuScenes/{track.scene}/{track.camera}"

    def packet(self, track, index, keys=None):
        token = track.tokens[index]
        base = f"{self.prefix(track)}/{token}"
        with gzip.open(self.checked(base + ".json.gz"), "rt") as source:
            receipt = json.load(source)
        expected = (track.scene, track.camera, token, index + 1)
        observed = tuple(receipt[k] for k in ("scene", "camera", "token", "observation_number"))
        if expected != observed:
            raise ValueError("frame association or chronological mismatch")
        with np.load(self.checked(base + ".npz"), allow_pickle=False) as packet:
            if packet["conditions"].tolist() != [track.condition]:
                raise ValueError("condition mismatch")
            ids = packet["feature_id"]
            weights = packet["weights"][6]
            if (len(ids) != receipt["features"] or len(ids) != len(np.unique(ids))
                or weights.shape != ids.shape or not np.isfinite(weights).all()
                or weights.min() < -2e-7 or weights.max() > 4 + 2e-7
                or abs(weights.mean() - 1) >= 2e-7):
                raise ValueError("feature association or oracle weight constraints failed")
            names = packet.files if keys is None else keys
            known = {"feature_id": ids, "weights": packet["weights"]}
            return {k: known[k] if k in known else packet[k] for k in names}

    def camera_metadata(self, tracks):
        for name, record in self.metadata_identity.items():
            path = self.metadata / name
            if path.stat().st_size != record["bytes"] or file_digest(path) != record["sha256"]:
                raise ValueError(f"nuScenes metadata identity mismatch: {name}")
        wanted = {(token, t.camera) for t in tracks for token in t.tokens}
        sample_ids = {token.encode() for token, _ in wanted}
        sensors = {r["token"]: r["channel"] for r in read_json(self.metadata / "sensor.json")}
        calibrated = {r["token"]: r for r in read_json(self.metadata / "calibrated_sensor.json")}
        matched = {}
        # Streaming parser for the frozen flat, pretty-printed nuScenes sample_data.json.
        with (self.metadata / "sample_data.json").open("rb") as source:
            previous = None
            for line in source:
                stripped = line.lstrip()
                if stripped.startswith(b'"token":'):
                    previous = stripped
                if not stripped.startswith(b'"sample_token":') or stripped.split(b'"')[3] not in sample_ids:
                    continue
                if previous is None:
                    raise ValueError("unexpected sample_data schema")
                record = [b"{", previous, stripped]
                for line in source:
                    if line.lstrip().startswith(b"}"):
                        break
                    record.append(line)
                row = json.loads(b"".join(record) + b"}")
                cal = calibrated[row["calibrated_sensor_token"]]
                key = row["sample_token"], sensors[cal["sensor_token"]]
                if not row["is_key_frame"] or key not in wanted:
                    continue
                if key in matched:
                    raise ValueError(f"duplicate sample_data identity {key}")
                matched[key] = (np.array(cal["camera_intrinsic"]), (row["width"], row["height"]),
                                int(row["timestamp"]))
        if matched.keys() != wanted:
            raise ValueError(f"metadata coverage mismatch: {len(matched)} of {len(wanted)}")
        return matched

    def geometry(self, track, metadata):
        path = self.checked("ceiling/recovered-calibration-and-geometry.tar", rehash=False)
        member = f"2026-11-17-online-spatial-formal/calibration/{track.condition}/{track.scene}.json.gz"
        with tarfile.open(path, "r:") as container:
            source = container.extractfile(member)
            payload = source.read()
        expected = self.geometry_blocks[track.condition][track.scene]["sha256"]
        if sha256(payload).hexdigest() != expected:
            raise ValueError("calibration geometry block hash mismatch")
        rows = json.loads(gzip.decompress(payload))["records"][:40]
        if tuple(r["sample_token"] for r in rows) != track.tokens:
            raise ValueError("calibration and oracle chronology disagree")
        output = []
        truth = None
        for token, row in zip(track.tokens, rows):
            state = row["states"][track.camera]
            intrinsic, size, time = metadata[token, track.camera]
            if int(state["camera_timestamp"]) != time:
                raise ValueError("camera metadata timestamp mismatch")
            candidate = np.asarray(state["injected_Q"])
            if truth is not None and not np.array_equal(candidate, truth):
                raise ValueError("injected correction changed across a track")
            truth = candidate
            output.append((np.asarray(state["perturbed_camera2lidar"]), intrinsic, size, time))
        return tuple(output), Rotation.from_matrix(truth).inv().as_rotvec()


def prepare_frame(evaluator, packet, geometry):
    pose, intrinsic, size, _ = geometry
    points = (packet["xyz"] - pose[:3, 3]) @ pose[:3, :3]
    return evaluator.prepare_frame(points, intrinsic, packet["image_edge_xy"], size,
                                   packet["weights"][6], packet["feature_id"])
