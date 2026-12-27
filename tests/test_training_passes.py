"""Check samples separately from game averages. One terminal result labels both movers."""
from copy import deepcopy

import pytest

from go_study.training_passes import count, validate


def test_selected_color_outcome_and_first_ten_plies():
    """The played action need not be the entire target. A draw does not count as a victory."""
    g = {"id":"a","size":9,"winner":-1,"moves":[0,81]*6,
         "decisions":[{"legal":[0,81],"visits":[8,8]} for _ in range(12)]}
    g["decisions"][1] = {"legal":[81],"visits":[0,16]}
    drawn = dict(g,id="b",winner=0)
    # First forced White pass and an unselected winning pass must stay outside the rates.
    r = count([g,drawn],{"a/0","a/1","a/3","b/7","a/10","a/11"})
    assert r["forced"]==1
    assert r["white"]["all"]=={"choices":3,"passes":3,"visits":24}
    assert r["white"]["opening"]==r["white"]["won"]=={"choices":2,"passes":2,"visits":16}
    assert r["black"]["opening"]=={"choices":1,"passes":0,"visits":8}
    assert r["black"]["won"]=={"choices":0,"passes":0,"visits":0}
    assert r["black"]["all"]["choices"]==2
    validate(r,6,16)
    with pytest.raises(ValueError,match="sample"):
        validate(r,5,16)
    for k,value in (("choices",4),("passes",7),("visits",33)):
        bad = deepcopy(r)
        bad["white"]["won"][k] = value
        with pytest.raises(ValueError):
            validate(bad,6,16)
