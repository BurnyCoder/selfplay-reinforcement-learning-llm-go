"""A terminal loss has a negative value even if rescaling hides it in the old PUCT ordering."""
from collections import Counter

import numpy as np
import pytest

from go_study.go import State
from go_study.registry import DESIGN
from go_study.uniform_audit import compare_rules, observe


def test_scale_only_intervention_changes_second_traversal():
    # Black is behind by komi and White has just passed. The position is legal and nonterminal.
    state = State(9).play(0).play(1).play(2).play(81)
    assert state.margin<0 and state.turn==1
    # Ensure White has an adjacent stone, so the area check above is not a one-color board.
    p = state.legal.astype(float)
    p[-1] = 10000.
    p[3] = 5.
    p /= p.sum()
    n = DESIGN["search"]["simulations"]
    d = {"policy":p.tolist(),"visits":[0]*81+[n],"q":[0.]*81+[-1.],"seed":23,"value":.8,"evaluations":1}
    r = compare_rules(state,d)
    assert r["next"]==3 and r["signed_next"]==3 and r["old"]==81
    assert r["scaled"]==0 and r["signed_pass"]<0<r["signed_other"]
    d["q"][-1] = 1.
    with pytest.raises(ValueError):
        compare_rules(state,d)


def test_same_positions_uniform_expectation_and_pass_counts():
    s = State(9).play(0).play(1).play(2).play(81)
    counts = Counter()
    observe(counts,s,81,1)
    assert counts["player"]==counts["passes"]==counts["behind"]==counts["ends_loss"]==1
    assert counts["uniform_on_player"]==pytest.approx(1/len(s.placements))
    observe(counts,s,81,-1)
    assert counts["bot_passes"]==counts["bot"]==1 and counts["player"]==1
    assert np.isclose(counts["uniform_on_player"],1/len(s.placements))
