"""Join Phase IV finite-bank attribution and descriptor witnesses without rescoring bank rows."""
from pathlib import Path
import json

import numpy as np

from descriptor_frame import evaluate_descriptor_frame
from matched_bank import score_matched_bank
from phase_iii.execution import array_save, atomic_json, digest
from phase_iii.geometry import rotation_error


def frame_pipeline(
    path, bank_receipt, state_receipt, identity, *, root, archived_ids, descriptor_frame,
    local_outputs, evaluate_candidate, truth, config, check,
):
    """Read accepted matrix and state receipts, then commit auditable frame evidence."""
    root, path = Path(root), Path(path)
    witness_path = path.with_suffix(".npz")
    if path.is_file():
        receipt = json.loads(path.read_bytes())
        if receipt["identity"] != identity or digest(witness_path) != receipt["witness_sha256"]:
            raise ValueError("Phase IV cached frame changed")
        return receipt
    check()
    bank_path = root / bank_receipt["path"]
    state_path = root / state_receipt["path"]
    if digest(bank_path) != bank_receipt["sha256"] or digest(state_path) != state_receipt["sha256"]:
        raise ValueError("Phase IV dependency readback hash mismatch")
    with np.load(bank_path, allow_pickle=False) as bank, np.load(state_path, allow_pickle=False) as state:
        np.testing.assert_array_equal(archived_ids, bank["feature_ids"])
        np.testing.assert_array_equal(archived_ids, state["feature_ids"])
        if str(bank["freeze_sha256"]) != identity["pretest_sha256"] or str(state["freeze_sha256"]) != identity["pretest_sha256"]:
            raise ValueError("matrix and state receipts have inconsistent pre-Test identity")
        rotations = bank["rotations_rad"]
        feature_losses = bank["feature_losses"]
        matched = score_matched_bank(rotations, feature_losses, state["weights"], local_outputs,
                                     evaluate_candidate, truth, tolerances=config["tie_tolerances"], check=check)
        errors = np.rad2deg(rotation_error(truth, rotations))
        result, witnesses = evaluate_descriptor_frame(feature_losses=feature_losses,
                                                        candidate_errors_deg=errors,
                                                        **descriptor_frame, **config["descriptor"], check=check)
    keys = {}
    arrays = {}
    for condition, controls in witnesses.items():
        keys[condition] = {}
        for control, values in controls.items():
            key = f"weight_{len(arrays):03}"
            keys[condition][control] = key
            arrays[key] = values
    array_save(witness_path, feature_ids=np.asarray(archived_ids), **arrays)
    report = {"identity": identity, "matrix_sha256": bank_receipt["sha256"],
              "state_sha256": state_receipt["sha256"], "witness_sha256": digest(witness_path),
              "witness_keys": keys, "matched_search": {
                  "per_method": matched["per_method"], "new_evaluations": matched["new_evaluations"],
                  "candidate_rotations_rad": matched["candidate_rotations_rad"].tolist(),
                  "geometry_errors_deg": matched["candidate_errors_deg"].tolist(),
                  "weighted_losses": matched["weighted_losses"].tolist(),
              },
              "descriptor_ceiling": result}
    atomic_json(path, report)
    return report
