import gzip
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from phase_ii.archive import Archive
from phase_ii.common import file_digest


class ArchiveTests(unittest.TestCase):
    def test_schema_and_feature_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = Archive.__new__(Archive)
            archive.root = root
            track = SimpleNamespace(scene="s", camera="CAM_FRONT", tokens=("token",), condition="c")
            prefix = archive.prefix(track)
            data = root / prefix
            data.mkdir(parents=True)
            packet = data / "token.npz"
            weights = np.ones((7, 2))
            np.savez(packet, conditions=["c"], feature_id=[1, 2], weights=weights)
            receipt_path = data / "token.json.gz"
            receipt = dict(scene="s", camera="CAM_FRONT", token="token", observation_number=1, features=2)
            with gzip.open(receipt_path, "wt") as f:
                json.dump(receipt, f)
            archive.files = {
                str(path.relative_to(root)): {"bytes": path.stat().st_size, "sha256": file_digest(path)}
                for path in (packet, receipt_path)
            }
            self.assertEqual(list(archive.packet(track, 0, keys=("feature_id",))), ["feature_id"])
            track.condition = "different"
            with self.assertRaisesRegex(ValueError, "condition mismatch"):
                archive.packet(track, 0)
            track.condition = "c"
            packet.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "verification failed"):
                archive.packet(track, 0)

    def test_streaming_metadata_checks_exact_tokens_and_camera(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Archive.__new__(Archive)
            archive.metadata = Path(tmp)
            files = {
                "sensor.json": [{"token": "front", "channel": "CAM_FRONT"}],
                "calibrated_sensor.json": [
                    {"token": "cal", "sensor_token": "front", "camera_intrinsic": np.eye(3).tolist()}
                ],
                "sample_data.json": [
                    {"token": "sampledata", "sample_token": "sample", "is_key_frame": True,
                     "calibrated_sensor_token": "cal", "width": 100, "height": 50, "timestamp": 1234}
                ],
            }
            archive.metadata_identity = {}
            for name, rows in files.items():
                path = archive.metadata / name
                path.write_text(json.dumps(rows, indent=2))
                archive.metadata_identity[name] = {"bytes": path.stat().st_size, "sha256": file_digest(path)}
            track = SimpleNamespace(camera="CAM_FRONT", tokens=("sample",))
            matrix, shape, timestamp = archive.camera_metadata([track])["sample", "CAM_FRONT"]
            np.testing.assert_array_equal(matrix, np.eye(3))
            self.assertEqual(shape, (100, 50))
            self.assertEqual(timestamp, 1234)
            track.camera = "CAM_BACK"
            with self.assertRaisesRegex(ValueError, "coverage mismatch"):
                archive.camera_metadata([track])
