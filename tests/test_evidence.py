"""Independently audit the reinforcement learning traces and public rehearsal labels."""
from copy import deepcopy

import pytest

from go_study.calibration import development
from go_study.evidence import audit_blocks, frames, validation
from go_study.records import read_lines
from go_study.scripted import Quiet, Scripted
from go_study.training import Runner, Spec, Workspace


def test_scripted_evidence_and_selected_transitions(tmp_path):
    spec = Spec(development("post","A",0,"scripted"),9,64,blocks=2,parallel=10)
    space = Workspace(tmp_path/"results",tmp_path/"work")
    summary = Runner(spec,Scripted(),Quiet(),space).run()
    stats = audit_blocks(spec,space,summary)
    assert sum(x["games"] for x in stats)==20
    assert sum(x["examples"] for x in stats)==128
    sample = next(read_lines(space.games(1)))
    shown = frames(sample)
    assert shown["states"][0]["board"][0]=="........." and shown["states"][-1]["turn"] in (-1,1)
    assert shown["margin"]==sample["margin"]
    fake = deepcopy(summary)
    fake["blocks"][0]["positions"] += 1
    with pytest.raises(ValueError):
        audit_blocks(spec,space,fake)


def test_validation_rejects_failures(tmp_path):
    file = tmp_path/"pytest.log"
    file.write_text("tests/test_a.py::test_a PASSED [100%]\n1 passed, 1 failed in 0.1s",encoding="utf-8")
    with pytest.raises(ValueError):
        validation(file)
