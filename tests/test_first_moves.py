"""Check both Black players on precisely the same opening, including unvisited alternatives."""
from copy import deepcopy

import pytest

from go_study.first_moves import describe, note
from go_study.go import replay
from go_study.head_to_head import MODES


def sample():
    """Different opening choices are allowed. A shared board and the two roles are required."""
    h = [0,1,2,3]
    state = replay(7,h)
    val = {"id":"example","size":7,"sha256":"abc","openings":[h],"trials":3,"games":[]}
    moves = {"id":val["id"],"sha256":val["sha256"],"roots":[]}
    for mode in MODES:
        for index,color in enumerate((1,-1)):
            a = 4+index
            val["games"].append({"opening_id":0,"color":color,"mode":mode,"moves":[*h,a,49,49]})
            policy = [0.]*50
            policy[a],policy[6] = (.4,.6) if mode=="puct" else (.6,.4)
            visits,q = [0]*50,[0.]*50
            if mode=="puct":
                visits[a],q[a] = 3,-.25
            moves["roots"].append({"mode":mode,"opening_id":0,"move":a,
                                   "role":"player" if color==1 else "start","value":.1,
                                   "policy":policy,"visits":visits,"q":q,"legal":sorted(state.placements)})
    return val,moves


def test_both_policies_are_read_as_black_and_direct_has_no_search_estimate():
    game,roots = sample()
    moves = describe(game,roots)
    assert [r["move"] for r in moves]==["E1","F1","E1","F1"]
    assert moves[0]["top"]=="G1" and moves[0]["q"]==-.25 and moves[1]["side"]=="Initial"
    assert moves[2]["q"] is None and moves[2]["visits"]==0 and moves[3]["side"]=="Initial"
    assert moves[0]["board"]==moves[1]["board"] and moves[1]["p"]==.4
    assert sum(moves[1]["counts"])==3 and sum(moves[-1]["counts"])==0
    message = note(moves)
    assert "E1" in message and "F1" in message and "1/1" in message


def test_reject_swaps_corruption_or_unvisited_actions():
    game,roots = sample()
    for k,v in (("role","start"),("legal",[1,2]),("value",2),("policy",[.5,.5]),
                ("q",[2.]*50),("visits",[0]*50)):
        bad = deepcopy(roots)
        bad["roots"][0][k] = v
        with pytest.raises(ValueError):
            describe(game,bad)
    for k,v in (("id","another"),("sha256","different"),("roots",roots["roots"][1:])):
        with pytest.raises(ValueError):
            describe(game,dict(roots,**{k:v}))
    game["games"][0]["moves"][4] = 6
    with pytest.raises(ValueError):
        describe(game,roots)
