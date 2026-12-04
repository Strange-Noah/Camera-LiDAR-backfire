"""Fail closed before Phase IV Historical Test asset access."""
import hashlib
import json
from pathlib import Path

STAGE_R_STATUS = "CANCELLED_BY_PRETEST_PROTOCOL_AMENDMENT"
FIXED_BANK_FRAMES = [0, 9, 19, 29, 39]
CUMULATIVE_FRAMES = [0, 4, 9, 19, 39]
MODULES = {"final_historical_test", "search_ceiling", "descriptor_ceiling"}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def authorize(freeze_path, amendment_path, stage_x, actual):
    freeze_path = Path(freeze_path)
    if not freeze_path.is_file():
        raise ValueError("Phase IV PRETEST_FREEZE.json is required")
    freeze = json.loads(freeze_path.read_bytes())
    if not (
        freeze["status"] == "FROZEN"
        and freeze["stage_r_status"] == STAGE_R_STATUS
        and freeze["amendment_sha256"] == sha256(amendment_path)
        and stage_x["historical_test_used"] is False
        and freeze["population"] == {
            "tracks": 108, "scenes": 18, "frames_per_track": 40,
            "shared_bank_frames": FIXED_BANK_FRAMES, "cumulative_frames": CUMULATIVE_FRAMES,
        }
        and set(freeze["modules"]) == MODULES
        and all(freeze["modules"].values())
        and freeze["identities"] == actual
    ):
        raise ValueError("Phase IV pre-Test freeze or runtime identities disagree")
    return freeze
