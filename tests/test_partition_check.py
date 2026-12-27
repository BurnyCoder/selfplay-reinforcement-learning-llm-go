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
