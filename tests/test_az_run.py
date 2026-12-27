"""Audit the new end-to-end entry point, with no network calls."""
import pytest

from go_study.az_run import dispatch, example, reason_effect
from go_study.go import State


def test_language_example_distinguishes_prior_and_played_token():
    state = State(9).play(0)
    d = {"text":{"reason":" Build strength.","move":" ee","stop":"period","wdl":[.4,.4,.2]},
         "value":.2,"policy":[0.,.9]+[0.]*38+[.1]+[0.]*41,"visits":[0]*40+[16]+[0]*41}
    row = example(state,d,40,1)
    assert row["token"]==" ee" and row["action"]=="E5" and row["favorite"]=="B1"
    assert row["reason"]==" Build strength." and row["reward"]==-1
    assert row["visits"][40]==16 and row["policy"][40]==.1
    assert "B1" in row["favorite"]


def test_only_controlled_reason_interventions_are_summarized():
    rows = [{"original":[1,2],"donor":[1,2],"tv":0.,"dv":0.,"different_move":False},
            {"original":[1,3],"donor":[1,2],"tv":.4,"dv":.2,"different_move":True}]
    out = reason_effect(rows)
    assert out=={"positions":2,"changed_text":1,"mean_tv":.2,"mean_absolute_value_change":.1,"changed_top":1}
    with pytest.raises(ValueError):
        reason_effect([{**rows[1],"tv":1.5}])


def test_no_hidden_model_calls_on_verification(tmp_path):
    with pytest.raises(FileNotFoundError):
        dispatch("verify",tmp_path)
    with pytest.raises(ValueError):
        dispatch("train",tmp_path)
