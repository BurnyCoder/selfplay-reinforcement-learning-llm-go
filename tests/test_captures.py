"""Terminal games distinguish a real capture, a missed opportunity and a self-capture."""
from copy import deepcopy

import pytest

from go_study.captures import describe, scan, table
from go_study.go import replay


def cases():
    """Black can remove the single white stone at A1 by playing B1."""
    d = {"id":"fixture", "size":7, "trials":4, "openings":[[7,0]], "games":[]}
    examples = {}
    for i, a in enumerate([1, 3]):
        end = replay(7, [7,0,a,49,49])
        d["games"].append({"opening_id":0, "mode":"puct", "color":1, "moves":list(end.moves),
                           "margin":end.margin, "points":(1+end.winner)/2})
        vals = {k:[0]*50 for k in ("visits","policy","q")}
        vals["visits"][a], vals["q"][a] = 4, -.1
        vals["policy"][1], vals["policy"][3] = .7, .3
        examples["win" if i==0 else "loss"] = {**vals,"role":"player","value":.4,
            "game":i,"ply":3,"legal":list(replay(7,[7,0]).placements)}
    return d, examples


def test_captures_use_actual_legal_changes_and_do_not_infer_a_return():
    d, examples = cases()
    d["games"].append(deepcopy(d["games"][0]))
    result = describe(d, examples)
    stats = result["counts"]["puct"]["trained"]
    # The missed capture is still available on Black's next turn after White passes.
    assert stats == {"turns":6, "available":4, "taken":2, "stones":2, "suicides":0, "removed":0}
    assert result["examples"]["win"]["game"] == 0
    loss = result["examples"]["loss"]
    assert loss["ply"] == 3 and loss["played"]["name"] == "D1"
    assert loss["played"]["q"] == -.1
    assert loss["capture"]["name"] == "B1" and loss["capture"]["q"] is None
    assert loss["capture"]["p"] == .7 and loss["capture"]["stones"] == 1
    assert loss["actual"] != loss["alternative"]
    assert "B1" in " ".join(table({**d, "captures":result}))


def test_direct_and_suicide_are_not_captures_and_exclude_the_opening():
    h = [49,7,0,8,49,2]
    s = replay(7,h+[1,49,49])
    d = {"size":7, "trials":4, "openings":[h], "games":[{"opening_id":0, "mode":"direct",
         "color":-1, "points":1, "margin":s.margin, "moves":list(s.moves)}]}
    counts, examples = scan(d)
    row = counts["direct"]["initial"]
    assert not examples and row["turns"]==2
    assert row["suicides"]==1 and row["removed"]==2 and row["stones"]==0 and row["taken"]==0
    assert counts["direct"]["trained"]["turns"]==1


@pytest.mark.parametrize("change", ["role","visit","ply","omit","game","q"])
def test_changed_choice_or_invented_counterfactual_fails(change):
    d, examples = cases()
    r = examples["loss"]
    if change=="role":
        r["role"]="start"
    if change=="visit":
        r["visits"][1]=5
    if change=="q":
        r["q"][1]=1.
    if change=="ply":
        r["ply"]=2
    if change=="game":
        r["game"]=0
    if change=="omit":
        del examples["loss"]
    with pytest.raises(ValueError):
        describe(d,examples)
