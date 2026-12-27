"""The diagnostic in review 37 must cover every turn, even unselected positions."""
from copy import deepcopy

import pytest

from go_study.az_diagnostics import root_stats
from go_study.az_report import SCHEDULE
from go_study.records import read_json


def test_sign_visit_weight_and_loss():
    # An unweighted comparison of the two Q values would give the wrong sign.
    d = {"visits":[0,3,1],"q":[0.,-.5,1.],"value":.75}
    row = root_stats(d,-1)
    assert row["backed_up"]==-.125 and row["opposite"]==row["favored"]==1
    assert row["network_error"]==1.75**2 and row["search_error"]==.875**2
    assert row["zero_error"]==1 and row["root_value"]==.75
    d["value"] = 0.
    z = root_stats(d,0)
    assert z["favored"]==z["opposite"]==z["zero_error"]==z["network_error"]==0


def test_zero_backed_mean_is_not_opposite():
    d = {"visits":[1,1],"q":[1.,-1.],"value":-.5}
    assert root_stats(d,1)["opposite"]==0


@pytest.mark.parametrize("q",[[1.,0.],[0.,float("nan")],[0.,-1.01],[0.]])
def test_bad_unvisited_or_invalid_edge_means(q):
    with pytest.raises(ValueError):
        root_stats({"visits":[0,2],"q":q,"value":.4},1)


def test_terminal_returns_use_the_players_own_sign_for_either_color():
    from go_study.az_diagnostics import terminal_edge
    from go_study.go import replay

    for g in read_json(SCHEDULE)["games"]:
        if "winner" not in g:
            continue
        s = replay(9,g["moves"][:-1])
        d = deepcopy(g["decisions"][-1])
        terminal_edge(s,d)
        assert root_stats(d,g["winner"]*s.turn)["search_error"]==0
        d["q"][-1] *= -1
        with pytest.raises(ValueError):
            terminal_edge(s,d)
