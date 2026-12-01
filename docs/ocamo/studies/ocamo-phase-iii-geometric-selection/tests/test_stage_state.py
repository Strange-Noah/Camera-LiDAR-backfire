from pathlib import Path
import hashlib
import json

from phase_iii.stages import inspect


def test_stage_checkpoint_identity_and_isolation(tmp_path):
    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    config=tmp_path/"CONFIG.json"
    data=tmp_path/"output"
    config.write_text("{}")
    data.write_text("verified")
    receipt=tmp_path/"synthetic.json"
    d={"stage":"synthetic","config_sha256":digest(config),"dependencies":{},"status":"accepted",
       "outputs":[{"path":"output","sha256":digest(data)}]}
    receipt.write_text(json.dumps(d))
    state=inspect(tmp_path,config)
    assert state["synthetic"]=="ACCEPTED"
    assert state["mount_and_budget"]=="PENDING"
    assert state["historical_test"]=="BLOCKED_BY_DEPENDENCY"
    data.write_text("tampered")
    assert inspect(tmp_path,config)["synthetic"]=="CHECKSUM_MISMATCH"


def test_lease_acceptance_is_bounded_and_requires_authority():
    from datetime import datetime, timezone, timedelta
    from phase_iii.admission import quote
    now=datetime(2026,12,2,tzinfo=timezone.utc)
    args=dict(remaining_usd=3.,balance_usd=10.,compute_usd_hour=.15,temporary_usd_hour=.01,
              storage_usd_hour=.02,reserve_usd=.25,captured=now,now=now,confirmed=True,
              stop_verified=True,validated_input=True)
    budget=quote(**args)
    assert budget["admitted"] and budget["work_seconds"] < budget["lease_seconds"] <= 24*3600
    assert float(budget["maximum_estimated_charge_usd"])+args["reserve_usd"] <= args["remaining_usd"]
    assert not quote(**(args | {"confirmed":False}))["admitted"]
    assert not quote(**(args | {"captured":now-timedelta(seconds=601)}))["admitted"]
    assert not quote(**(args | {"stop_verified":False}))["admitted"]
