"""Regression checks for the two reported decisions, including counterfactual signs."""
from copy import deepcopy

import pytest

from go_study.decision_examples import FILE, check, describe
from go_study.records import read_json


def test_recorded_decisions_have_opposite_results_and_same_actor():
    """Unvisited alternatives have unknown search values, even when a referee knows the score."""
    record = read_json(FILE)
    win,miss = check(record)
    assert (win["side"],win["prior"],win["played"],win["finish"],win["actual"])==("Black","F8","pass",7,7)
    assert (miss["side"],miss["prior"],miss["played"],miss["finish"],miss["actual"])==("White","C9","B5",4,-8)
    for row in (win,miss):
        assert row["first"]==row["played"]
        assert row["prior"]!=row["played"]
        assert row["table"][0]["q"] is None
        assert sum(c["visits"] for c in row["table"])==record["trials"]
        assert "passes 1" in row["prompt"] and row["prompt"].endswith("Move\n")
        assert next(c for c in row["table"] if c["name"]=="pass")["q"]==(1. if row is win else None)


def test_tampering_with_actor_score_or_visits_is_rejected():
    record = read_json(FILE)
    for key in ("actor_block","winner","margin","ply"):
        wrong = deepcopy(record["examples"][1])
        wrong[key] += 1
        with pytest.raises(ValueError):
            describe(wrong)
    wrong = deepcopy(record["examples"][0])
    wrong["decision"]["q"][-1] = -1
    with pytest.raises(ValueError):
        describe(wrong)
    wrong = deepcopy(record["examples"][0])
    wrong["decision"]["visits"][-1] -= 1
    with pytest.raises(ValueError):
        describe(wrong)
