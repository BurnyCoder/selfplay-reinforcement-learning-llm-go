"""Never authorize a faster decoder because of a partial, divergent or unverified run."""
from copy import deepcopy

import pytest

from go_study.decode_check import ALL_WIDTHS, STEPS
from go_study.partition_check import choose_mode, result


def evidence():
    rows = []
    for w in ALL_WIDTHS:
        check = {"features":STEPS*w*1024,"exact":True,"max_abs":0.0,"unequal_cache_tensors":0,
                 "different_features":0,"eager":1.0,"replay":0.5}
        rows.append({"width":w,"tokens":2*STEPS,"samples":2,"exact":True,
                     "eager":[2.]*3,"replay":[1.]*3,"max_abs":0.,"comparisons":[deepcopy(check) for _ in range(6)]})
    return {"rows":rows,"shrinking":[{"width":w,"exact":True,"features":w*1024,
                                      "different_features":0,"max_abs":0.0,"unequal_cache_tensors":0}
                                     for w in reversed(ALL_WIDTHS)]}


def test_shrink_reordering_and_padded_projection_must_also_match():
    shared = evidence()
    assert result(shared)["speedup"]==2
    assert choose_mode({"shared":shared})=="shared"
    shared["shrinking"][3].update(unequal_cache_tensors=1,exact=False)
    assert not result(shared)["enable"]
    assert choose_mode({"shared":shared,"exact":evidence()})=="exact"
    assert choose_mode({"shared":shared,"exact":shared}) is None
    with pytest.raises(ValueError):
        choose_mode({"shared":shared})


def test_invalid_or_incomplete_timing_does_not_authorize_replay():
    for damaged in ("rows","shrinking"):
        raw = evidence()
        raw[damaged].pop()
        with pytest.raises(ValueError):
            result(raw)
    raw = evidence()
    raw["rows"][3]["comparisons"][3]["replay"] += 1
    with pytest.raises(ValueError):
        result(raw)
    with pytest.raises(ValueError):
        choose_mode({"shared":evidence(),"exact":evidence()})

def test_only_verified_candidate_activates_and_summary_keeps_failed_trials():
    from go_study import az_greedy
    from go_study.partition_report import describe, validated
    from go_study.registry import digest

    first,second = evidence(),evidence()
    first["shrinking"][3].update(unequal_cache_tensors=1,exact=False)
    for trial in (first,second):
        trial["decision"] = result(trial)
    raw = {"trials":{"shared":first,"exact":second},"mode":"exact","gpu":"test","torch":"test",
           "resources":{},"revision":"abc","input":digest(az_greedy.FILE),"completed":"now"}
    assert validated(raw)=="exact"
    assert list(describe(raw)["modes"])==["shared","exact"]
    assert not describe(raw)["modes"]["shared"]["enable"]
    for key,value in (("input","changed"),("mode","shared"),("failure","error")):
        with pytest.raises(ValueError):
            validated({**raw,key:value})
    second["decision"]["enable"] = False
    with pytest.raises(ValueError):
        validated(raw)
