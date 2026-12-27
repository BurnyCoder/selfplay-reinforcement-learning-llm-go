"""Verify the second-pass illustrations against the literal histories and all searched nodes."""
from copy import deepcopy

import pytest

from go_study import az_late
from go_study.records import read_json


def test_three_fully_replayed_cases():
    data = az_late.surface(read_json(az_late.PATH))
    avoid,miss,lost = data["cases"]
    assert (avoid["actor"],avoid["action"],avoid["margin"])==("Black","J5",-5)
    assert (miss["actor"],miss["action"],miss["margin"])==("White","B6",7)
    assert avoid["q"]==-1 and miss["q"] is None
    assert avoid["sequence"]==["pass","E4","G2"]+["J5"]*7+["pass"]+["J5"]*4+["pass"]
    assert miss["sequence"]==["D1","A5"]+["B6"]*3+["J4"]+["B6"]*3+["F2"]+["B6"]*6
    assert avoid["played"]["raw"]==pytest.approx(.000142854531)
    assert avoid["played"]["mixed"]==pytest.approx(.04688258998)
    assert miss["passed"]["mixed"]==pytest.approx(.03250522704)
    assert "three-in-a-line pass" in avoid["answer"] and "7 extra points" in miss["answer"]
    assert "immediate" in data["summary"]
    assert lost["action"]=="pass" and lost["margin"]==-1
    assert lost["sequence"]==["pass","E6","D9","H3","B6","D8","F5","pass",
                              "E8","G1","A5","D5","J9","pass","A9","C9"]
    assert lost["bound"]==lost["passed"]["visits"]==3 and lost["q"]==-1
    assert lost["other"]==13 and lost["placements"]==53 and lost["most_other"]==1
    assert -1<lost["min_other"]<lost["max_other"]<0
    for row in data["cases"]:
        assert row["sequence"].count("pass")==row["passed"]["visits"]
        assert row["sequence"].count(row["action"])==row["played"]["visits"]


def test_raw_data_must_agree_with_released_games():
    data = read_json(az_late.PATH)
    rows = [{"id":x["game"],"moves":x["moves"]+[81],"decisions":[{}]*(len(x["moves"])-1)+[x["decision"]]}
            for x in data["cases"]]
    az_late.reconcile(data,rows)
    with pytest.raises(ValueError):
        az_late.reconcile(data,rows[:-1])
    other = deepcopy(rows)
    other[0]["decisions"][-1]["text"]["reason"] = "post hoc edit"
    with pytest.raises(ValueError):
        az_late.reconcile(data,other)


@pytest.mark.parametrize("change",["leaf","turn","actor"])
def test_illustration_rejects_bad_leaf_state_or_weights(change):
    data = read_json(az_late.PATH)
    item = data["cases"][0]
    if change=="leaf":
        item["answers"][-1]["reason"] += "!"
    elif change=="turn":
        item["moves"][-2] = item["moves"][-1]
    else:
        data["actor"] = "replaced"
    with pytest.raises(ValueError):
        az_late.surface(data)
