"""No GPU or model calls. Check the decision rule before timing either execution path."""
from copy import deepcopy

import pytest

from go_study.actor_graphs import verify
from go_study.throughput import BATCHES, decision, probes


def record():
    return {"record":"timing","run_id":"dev-timing9-post-A-01","initial_and_final_equal":True,
            "search_equal":True,"reserved_extra_mib":520,
            "measurements":[{"batch":n,"eager":[.5,.4,.6],"graph":[.35,.32,.4]} for n in BATCHES]}


def test_only_verified_benefits_can_enable_graphs():
    data = record()
    assert decision(data)["enable"]
    assert not decision({**data,"search_equal":False})["enable"]
    assert not decision({**data,"initial_and_final_equal":False})["enable"]
    assert not decision({**data,"reserved_extra_mib":2400})["enable"]
    assert not decision({**data,"failure":"not_supported"})["enable"]
    candidate = deepcopy(data)
    for row in candidate["measurements"]:
        row["graph"]=[.47]*3
    assert not decision(candidate)["enable"]
    candidate["measurements"].pop()
    with pytest.raises(ValueError):
        decision(candidate)


def test_timing_probes_differ_at_each_endpoint_and_never_use_match_files():
    for size in (7,9):
        early,late = (probes(size,version) for version in (0,1))
        assert len(early)==len(late)==max(BATCHES)
        assert not {s.prompt for s in early} & {s.prompt for s in late}
        assert not any(s.done or not s.moves for s in early+late)


def test_same_action_does_not_excuse_changed_value():
    import torch

    values = torch.tensor([.4,.8])
    outputs = (torch.ones(2,82),values)
    verify(outputs,outputs)
    with pytest.raises(ValueError):
        verify(outputs,(outputs[0],values+1e-6))


def test_report_repeats_decision_and_distinguishes_failure():
    """Only matched timings support an estimate. A failed trial stays in the record."""
    from go_study.ledger import runtime_table

    case = record()
    case["decision"] = decision(case)
    table = runtime_table(case)
    assert "500.00" in table and "350.00" in table and "1.43×" in table
    assert "enabled" in table and "520" in table
    case["decision"]["enable"] = False
    with pytest.raises(ValueError):
        runtime_table(case)
    failed = {"failure":"RuntimeError","measurements":[]}
    failed["decision"] = decision(failed)
    text = runtime_table(failed)
    assert "RuntimeError" in text and "disabled" in text and "×" not in text
    assert runtime_table(None)==""
