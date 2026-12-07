"""One-frame real-data check against retained private pilot evidence."""
import argparse
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile
from time import perf_counter

import numpy as np

from .common import PROTOCOL, atomic_json, population
from .line_a.responses import Response, signed_to_ac, validate_weights
from .line_a.weight_space import constrained_response, max_margin


def check(archive, qp_iterations=150):
    train = {(t.scene, t.camera): t for t in population("train")}
    with tarfile.open(archive, "r:gz") as container:
        for member in container:
            if "/pilot-data/nuScenes/" not in member.name or not member.name.endswith(".npz"):
                continue
            scene, camera, name = member.name.split("/")[-3:]
            token = name.removesuffix(".npz")
            track = train.get((scene, camera))
            if not track or token not in track.tokens:
                continue
            record = container.getmember(member.name.removesuffix(".npz") + ".json.gz")
            payload = container.extractfile(member).read()
            receipt = json.loads(gzip.decompress(container.extractfile(record).read()))
            break
        else:
            raise ValueError("No eligible local Train pilot frame")
    assert (scene, camera, token, track.tokens.index(token) + 1) == tuple(
        receipt[k] for k in ("scene", "camera", "token", "observation_number"))
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        weights = data["weights"][6]
        assert len(weights) == len(np.unique(data["feature_id"])) == receipt["features"]
        assert data["conditions"].tolist() == [track.condition]
        validate_weights(weights, [len(weights)])
        observed = np.einsum("rsn,n->rs", data["delta"], weights)
        archived = np.asarray(receipt["weighted_probe"][6])
        np.testing.assert_allclose(observed, archived, atol=2e-8, rtol=1e-12)
        indices = [
            json.loads((PROTOCOL / "oracle_design.json").read_bytes())["radii_deg"].index(value)
            for value in (0.01, 0.1, 0.5)
        ]
        radii = np.repeat(np.deg2rad([0.01, 0.1, 0.5]), 13)
        signed = data["delta"][indices, :26].reshape(39, 2, len(weights)).transpose(2, 0, 1)
    odd, even = signed_to_ac(signed, radii)
    scales = json.loads((PROTOCOL / "v1_response_scales.json").read_bytes())
    response = Response(odd, even, np.array([len(weights)]), radii,
                        np.repeat(scales["s_a"], 13), np.repeat(scales["s_c"], 13))
    _, q, z = response.matrices(0, 1)
    start = perf_counter()
    solution, lp = max_margin(z, response.counts, 15.)
    gamma_oracle = float(np.min(z @ weights))
    qp = None
    if lp["status"] == "ACCEPTED":
        threshold = gamma_oracle + 0.5 * (lp["gamma"] - gamma_oracle)
        _, qp = constrained_response(q, z, weights, response.counts, threshold,
                                     0.5 * (solution + weights), qp_iterations)
    return dict(status="REAL-FRAME-SMOKE-PASS" if lp["status"] == "ACCEPTED"
                and qp and qp["status"] == "ACCEPTED" else "REAL-FRAME-PARTIAL",
                archive_member=member.name, packet_sha256=sha256(payload).hexdigest(),
                source="retained local pilot evidence", partition="train",
                observation=receipt["observation_number"], features=len(weights),
                archive_max_abs_error=float(np.max(np.abs(observed - archived))),
                gamma_oracle=gamma_oracle, LP=lp, QP=qp,
                qp_iterations_limit=qp_iterations,
                solver_wall_seconds=perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--qp-iterations", type=int, choices=(70, 150), default=150)
    args = parser.parse_args()
    atomic_json(args.output, check(args.archive, args.qp_iterations))
