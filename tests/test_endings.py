"""A symmetric one-step counterfactual, with no model or inference call."""
import pytest

from go_study.endings import intervention, summarize
from go_study.records import read_json
from go_study.registry import RESULTS


def test_only_first_opportunity_counts_even_if_later_opportunity_reverses():
    # Black at A1 would win after a second pass. Black instead allows White to win on area.
    game = {"moves":[0,81,1,2,81,81],"color":1,"points":0.}
    assert intervention(9,game)==(2,1.)
    assert intervention(9,{**game,"color":-1,"points":1.})==(2,0.)
    # White also wins with the empty board by compensation, on the second pass.
    assert intervention(9,{"moves":[81,81],"color":1,"points":0.})==(1,0.)
    with pytest.raises(ValueError):
        intervention(9,{**game,"points":1.})


def test_symmetric_replay_preserves_both_ordinary_comparisons():
    for path,search,direct in [("checks/head-to-head",0,1.5),("challenges/dev-match-base",14,31)]:
        record = read_json(RESULTS/(path+".json"))
        before = record["scores"]["direct"]["points"]
        rows = summarize(record)
        assert [rows[m]["points"] for m in ("puct","direct")]==[search,direct]
        assert before==record["scores"]["direct"]["points"]
        assert sum(len(t["changes"]) for t in rows.values())== (33 if search else 0)
