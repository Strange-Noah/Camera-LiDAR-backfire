"""Local regression fixtures for new real queue receipts. No sensor data."""
import json

import pytest

from phase_iii import run
from phase_iii.execution import atomic_json


def test_result_atomic_and_independent_stage_paths(tmp_path):
    output=tmp_path/"queues/core/00/00/checkpoint.json"
    atomic_json(output,{"status":"accepted"})
    assert not output.with_suffix(".partial").exists()
    assert json.loads(output.read_text())=={"status":"accepted"}
    assert not (tmp_path/"queues/effective/00/00/checkpoint.json").exists()
    assert not (tmp_path/"queues/landscape/00/00/checkpoint.json").exists()


def test_partial_bank_cannot_trigger_selection(tmp_path,monkeypatch):
    monkeypatch.setattr(run,"checkpoints",lambda *_:{})
    with pytest.raises(ValueError,match="incomplete"):
        run.select_discrete(tmp_path)
    with pytest.raises(ValueError,match="incomplete"):
        run.select_discrete(tmp_path,validation=True)


def test_exact_completed_population_is_required_and_discrete_choice_is_deterministic(tmp_path,monkeypatch):
    def record(tie,good,wrong):
        return dict(max_tie_error=tie,success={"0.5":good},so3_deg=0.3 if good else 4.,
                    competitive_far=wrong)
    methods={"M":record(1,True,0),"Oracle":record(1,True,0),"Uniform":record(2,True,3),
             "D2":record(3,True,1),"D3":record(3,False,2),"D4":record(3,True,0)}
    frame=dict(status="accepted",output={"landscape":{"per_method":methods}})
    monkeypatch.setattr(run,"checkpoints",lambda *_:{k:frame for k in range(5)})
    winner,summary=run.select_discrete(tmp_path)
    assert winner=="D4" and summary["M"]["success"]==1
    assert run.select_discrete(tmp_path,validation=True)["D3"]["success"]==0
