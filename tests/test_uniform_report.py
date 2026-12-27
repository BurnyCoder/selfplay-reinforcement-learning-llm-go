"""Reproduce the observed all-pass search, without simulating an unwritten next game."""
from copy import deepcopy

import pytest

from go_study import uniform_audit as ua
from go_study.records import read_json
from go_study.registry import RESULTS
from go_study.value_check import PILOT


def test_observed_denominators_and_terminal_choice():
    from go_study.uniform_report import lines, story

    data = read_json(ua.FILE)
    pilot = read_json(RESULTS/"runs"/(PILOT.run_id+".json"))
    result = ua.view(data,pilot)
    assert [r["games"] for r in result["table"]]==[8]*4
    r = result["table"][1]
    assert (r["player"],r["passes"],r["bot"],r["bot_passes"],r["losses"])==(270,201,273,8,8)
    assert r["uniform_on_player"]==pytest.approx(6.364513665074849)
    detail = result["trial"]
    assert detail["alternative"]=="H2" and detail["signed_next"]!=detail["old"]
    assert len(lines(result))==4 and "H2" in story(result)
    changed = deepcopy(data)
    changed["games"][0]["match_seed"] += 1
    with pytest.raises(ValueError):
        ua.view(changed,pilot)


def test_checkpoint_table_cannot_pool_random_and_starting_qwen():
    from go_study.match_overview import rows

    study = read_json(RESULTS/"study.json")
    table = rows(study)
    assert table[0]["label"]=="English, token probabilities"
    old = next(r for r in table if r["label"]=="Post-trained, Go heads")
    assert old["search"]=="0/0/32" and old["direct"]=="1/1/30"
    assert old["uniform"]=="0/0/8" and old["start_uniform"]=="1/0/7"
    assert any(line["search"]=="11/0/21" for line in table)
    # Verify a pending row even after the language run is finished.
    study.pop("az",None)
    assert rows(study)[0]["search"]=="Pending"
