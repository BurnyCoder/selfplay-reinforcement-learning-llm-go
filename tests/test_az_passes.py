"""Pass behavior is a diagnostic only. The game result remains the primary measure."""
from collections import Counter

import pytest

from go_study.az_passes import add_choice, display, limit, stress
from go_study.go import State
from go_study.records import read_json
from go_study.uniform_audit import FILE


def test_second_pass_sign_winning_chance_and_alternative_count():
    # Black loses immediately if it follows White's pass. A pass at the root cannot be a winner.
    s = State(9).play(0).play(1).play(2).play(81)
    assert s.margin<0 and s.turn==1
    counts = Counter()
    d = {"role":"player","visits":[1]*12+[0]*69+[4],"policy":[.01]+[0]*80+[.99]}
    add_choice(counts,s,s.pass_move,d)
    assert counts["player"]==counts["passes"]==counts["behind"]==counts["ends_loss"]==1
    assert counts["uniform_on_player"]==pytest.approx(1/len(s.placements))
    assert counts["can_win"]==0 and counts["can_lose"]==1
    # More than four visits are impossible even with near-unit prior and 16 traversals.
    d["visits"][0] = 0
    d["visits"][-1] += 1
    with pytest.raises(ValueError,match="bound"):
        add_choice(Counter(),s,s.pass_move,d)
    white = State(9).play(0).play(1).play(81)
    assert white.margin<0 and white.turn==-1
    add_choice(counts,white,2,{"role":"start","visits":[1]*16+[0]*66,"policy":[1/16]*16+[0]*66})
    assert counts["can_win"]==counts["unvisited_win"]==1 and counts["won_by_pass"]==0
    add_choice(counts,white,81,{"role":"uniform"})
    assert counts["can_win"]==2 and counts["won_by_pass"]==1 and counts["unvisited_win"]==1
    assert counts["behind"]==1 and counts["passes"]==2


def test_bound_and_real_prior_with_controlled_nonterminal_returns():
    assert limit(1.,16)==4 and limit(.4,16)==1
    rows = stress(read_json(FILE))
    assert [r["for_root"] for r in rows]==[-1,0,1]
    assert all(r["pass_visits"]<=r["limit"]==4 for r in rows)
    # This is simulated search over archived priors. No missing Qwen reply is reconstructed.
    assert rows[0]["action"]=="pass" and rows[0]["pass_visits"]==4
    assert rows[-1]["action"]!="pass"


def test_display_keeps_uniform_opponent_and_no_choice_cases_separate():
    counts = Counter(player=7,passes=2,behind=1,uniform_on_player=.125,can_win=1,won_by_pass=1,
                     ends_loss=1,can_lose=3)
    panels = {k:{"choices":{a:dict(counts),b:{"forced_player":1}}} for k,a,b in (
        ("primary","final","start"),("uniform-start","start","uniform"),("uniform-final","final","uniform"))}
    d = display(panels)
    assert len(d["rows"])==6 and d["rows"][0][1:] == ["2/7","0.12",1,0,"1/3","1/1",0]
    assert d["rows"][1][5]=="0/0" and "unresolved" in d["note"]
    assert d["rows"][-1][1]=="0/0" and d["rows"][-1][-1]==1 and "Bot" in d["rows"][-1][0]
    assert all("Reserve" not in row[0] for row in d["rows"])

def test_render_does_not_combine_roles_or_treat_simulation_as_match():
    from test_az_plots import release

    from go_study.az_report import brief, card, evaluation
    from go_study.verbal import NAME

    sample = release(NAME,True)
    p = sample["evaluation"]
    for document in (brief(sample),card(sample,"a"*40),evaluation(p)):
        assert "When did each player pass?" in document
        assert "Final · Primary" in document and "Start · Reserve" in document
        assert "Bot vs start" in document and "Bot vs final" in document
        assert "0/0" in document and "3/27" in document
    assert "tied" in evaluation(p) and "unvisited" in evaluation(p)
