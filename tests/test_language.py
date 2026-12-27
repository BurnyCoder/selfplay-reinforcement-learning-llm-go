"""A public answer is not a recorded reason from a game that used numerical heads."""
from copy import deepcopy

import pytest

from go_study.language_probe import LIMIT, STAGES, analyze, cases, instruction, parse, verify
from go_study.records import read_json
from go_study.registry import RESULTS
from go_study.value_check import PILOT


def test_board_questions_do_not_leak_the_win_or_the_recorded_choice():
    boards = cases()
    assert [b["active"] for b in boards]==["first","first","final"]
    assert [b["played"] for b in boards]==["pass","B5","pass"]
    for b in boards:
        prompt = instruction(b["state"])
        assert "Legal moves" in prompt and "pass" in prompt and "A B C D E F G H J" in prompt
        assert all(w not in prompt.lower() for w in ("previously played","search","winner","winning","margin"))
    assert [analyze(b,"Move: pass\nReason: To end the game.")["wins_now"] for b in boards]==[True,True,False]
    r = analyze(boards[2],"Move: D3\nReason: I can take a stone.")
    assert r["legal"] and r["taken"]==1 and not r["same"]
    assert not analyze(boards[2],"Move: D2\nReason: Test.")["legal"]


def test_move_parser_never_repairs_a_second_action_or_an_out_of_range_move():
    assert parse("Move: b5\nReason: I connect.") == ("B5","I connect.")
    assert parse("Move: PASS\nReason: I stop.") == ("pass","I stop.")
    for bad in ["D3","Move: D3 or D4\nReason: Two.", "Move: I9\nReason: Illegal.",
                "Move: A3\nReason: ", "Move: B3\nReason: a\nMove: F2"]:
        assert parse(bad)==(None,None)


def test_archive_requires_every_pair_in_order_and_rechecks_response():
    boards = cases()
    run = read_json(RESULTS/"runs"/f"{PILOT.run_id}.json")
    data = {"source":PILOT.run_id,"limit":LIMIT,"rows":[]}
    for stage in STAGES:
        for i,b in enumerate(boards):
            answer = "Move: pass\nReason: End."
            data["rows"].append({"stage":stage,"case":i,"export":run["reload"]["exports"][stage],
                "question":instruction(b["state"]),"answer":answer,"token_ids":[4,5],"stop":"eos",
                "check":analyze(b,answer)})
    verify(data)
    for field,value in (("answer","Move: C3\nReason: Other."),("check",{}),("stage","final"),
                        ("export","changed"),("question","other"),("token_ids",[])):
        copy = deepcopy(data)
        copy["rows"][0][field]=value
        with pytest.raises(ValueError):
            verify(copy)
    data["rows"].pop()
    with pytest.raises(ValueError):
        verify(data)
