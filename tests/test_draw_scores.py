"""Verify the development prediction with constructed legal histories and known scores."""
import pytest

from go_study.draw_scores import components, count, decision, report
from go_study.go import verify_replay


def game(gid,moves):
    """The independent board library establishes the expected margin."""
    margin = verify_replay(9,moves)
    return {"size":9,"id":gid,"moves":moves,"margin":margin,"winner":(margin>0)-(margin<0)}


def ending(black):
    """White answers the last placement in the opposite corner, then both pass."""
    return [m for b in black[:-1] for m in (b,81)]+[black[-1],80,81,81]


def test_empty_points_and_stones_give_different_draws():
    a = game("a",ending(range(8)))
    b = game("b",ending([9,1,2,3,4,5,6]))
    assert a["margin"]==b["margin"]==0
    simple,territory = components(a),components(b)
    assert simple["placed"]==[8,1] and simple["unclaimed"]==72
    assert simple["removed"]==simple["empty"]==[0,0]
    assert territory["placed"]==[7,1] and territory["empty"]==[1,0]
    assert territory["removed"]==[0,0] and territory["unclaimed"]==72
    c = game("c",[81,81])
    d = count([a,b,c],["a/1","a/2","b/0","c/1"])
    assert (d["games"],d["draws"],d["neither"])==(3,2,1)
    assert d["no_removals"]==2 and d["no_empty"]==1
    assert d["selected_draws"]==3 and d["selected"]==4
    assert d["examples"]["both"]["id"]=="a" and d["examples"]["other"]["id"]=="b"


def test_capture_and_odd_final_ply_use_the_correct_sign():
    d = components(game("capture",[1,0,9,80,81,81]))
    assert d["removed"]==[0,1] and d["empty"]==[1,0] and d["margin"]==-5
    odd = components(game("odd",[1,81,81]))
    assert odd["margin"]==74 and odd["turns"]==[2,1]
    assert odd["empty"]==[80,0] and odd["passes"]==[1,1]
    with pytest.raises(ValueError,match="margin"):
        components(dict(game("bad",[81,81]),margin=1))


def test_even_one_suicidal_group_counts_as_removed():
    """A1 occupied by Black, White surrounds it and B1, then Black self-captures two."""
    row = components(game("self",[0,9,81,10,81,2,1,81,81]))
    assert row["removed"]==[2,0]


@pytest.mark.parametrize("final,expected",[(0,"unassessable"),(1,"contradicted"),(2,"supported")])
def test_prediction_excludes_descriptive_games_and_waits_for_all_blocks(final,expected):
    rows = [{"block":i,"draws":100 if i<=7 else 0,"neither":100 if i<=7 else 0} for i in range(1,17)]
    rows[-1].update(draws=2 if final else 0,neither=final)
    assert decision(rows[:-1])["status"]=="pending"
    result = decision(rows)
    assert result=={"status":expected,"draws":rows[-1]["draws"],"neither":final}
    with pytest.raises(ValueError):
        decision(rows[:8]+rows[9:])


def test_saved_draw_examples_match_area_and_first_game_order():
    """Replay all compact examples and require the first occurrence of each type in the figure."""
    from go_study.draw_scores import RESULT, examples, figure
    from go_study.records import read_json

    d = read_json(RESULT)
    ids = {}
    for row in d["blocks"]:
        for name,ex in row["examples"].items():
            record = game(ex["id"],ex["moves"])
            assert record["margin"]==0 and components(record).items()<=ex.items()
            ids.setdefault(name,ex["id"])
    assert {k:v["id"] for k,v in examples(d["blocks"]).items()}==ids
    assert figure(d).size==(1440,610)


def test_no_draw_keeps_the_denominator_and_does_not_invent_an_example():
    row = count([game("empty",[81,81])],["empty/0"])
    assert row["draws"]==row["unclaimed"]==0 and row["examples"]=={}
    text = report({"blocks":[dict(row,block=1)]})
    assert "pending" in text.lower() and "—" in text and "Example game" not in text
