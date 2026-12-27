"""Check the first scheduled move, pass replay and records against a complete mock tournament."""
from copy import deepcopy
from dataclasses import asdict

import pytest

from go_study.calibration import development
from go_study.evaluation import Evaluator
from go_study.evidence import audit_evaluation
from go_study.go import replay
from go_study.paired_play import check, note_game, replay_pilot
from go_study.records import read_lines
from go_study.scripted import Quiet, Scripted
from go_study.training import Spec, Workspace
from go_study.value_check import PILOT


@pytest.fixture
def recorded(tmp_path):
    class PassBot:
        def play(self,name,states,seeds):
            return [(s.pass_move,{"fixture":"always pass"}) for s in states]

    job = development("post","A",0,"scripted")
    spec = Spec(job,7,64,parallel=8,trials=2,blocks=1)
    player = Scripted()
    space = Workspace(tmp_path,tmp_path/"work")
    for name in ("start","final"):
        player.export(space.weights(name))
    ev = Evaluator(spec,player,PassBot(),Quiet(),space).run()
    return spec,space,ev


def test_exact_board_for_search_and_direct_before_and_after(recorded):
    spec,space,ev = recorded
    notes = {}
    assert audit_evaluation(spec,space,notes)==ev
    check(notes,asdict(spec),ev,ev["identity"]["weights"])
    from go_study.paired_play import verify
    from go_study.records import write_json

    write_json(space.raw/"config.json",asdict(spec))
    record = {"config":asdict(spec),"reload":{"exports":ev["identity"]["weights"]},
              "evaluation":ev,"paired":notes}
    assert verify(space.raw,record)["games"]==ev["scheduled"]
    assert "passes" not in notes
    assert len(notes["behavior"])==24
    first_group = notes["behavior"][0]
    assert first_group["games"]==8 and first_group["plies"]>=16
    assert first_group["opponent"]=="tactical"
    altered = deepcopy(notes)
    altered["behavior"][0]["black"]["early_passes"] = 99
    with pytest.raises(ValueError,match="pass"):
        check(altered,asdict(spec),ev,ev["identity"]["weights"])
    with pytest.raises(ValueError,match="group"):
        check(dict(notes,behavior=notes["behavior"][:-1]),asdict(spec),ev,ev["identity"]["weights"])
    assert len(notes["moves"])==4
    first = next(read_lines(space.raw/"matches.jsonl.zst"))
    s = replay(7,first["opening"])
    assert notes["prompt"]==s.prompt and notes["board"]==list(s.rows)
    m = notes["moves"][0]
    assert m["move"]==first["moves"][len(s.moves)]
    assert m["visits"]==first["decisions"][0]["visits"][m["move"]]
    assert notes["moves"][-1]["visits"] is None
    with pytest.raises(ValueError):
        note_game(notes,first)
    changed = deepcopy(notes)
    changed["moves"][0]["checkpoint"] = "final"
    with pytest.raises(ValueError):
        check(changed,asdict(spec),ev,ev["identity"]["weights"])
    with pytest.raises(ValueError,match="weights"):
        check(notes,asdict(spec),ev,{"start":"other"})
    with pytest.raises(ValueError,match="opening"):
        check(dict(notes,prompt="wrong"),asdict(spec),ev,ev["identity"]["weights"])


def test_pilot_replay_guards_counts_and_preserves_every_original_game(recorded):
    _,space,ev = recorded
    # Give a copy of the validated fixture the pilot identity to exercise only reporting.
    from go_study.katago import Engine

    ev["identity"]["spec"]["job"] = asdict(PILOT)
    ev["identity"]["engine"] = Engine("evaluation",7,None).identity
    ev["run_id"] = PILOT.run_id
    before = deepcopy(ev)
    notes = {}
    for g in read_lines(space.raw/"matches.jsonl.zst"):
        g["run_id"] = PILOT.run_id
        note_game(notes,g)
    check(notes,ev["identity"]["spec"],ev,ev["identity"]["weights"])
    assert before==ev
    assert sum(sum(row["counts"].values()) for row in notes["passes"])==ev["scheduled"]
    if notes["changes"]:
        altered = deepcopy(notes)
        altered["changes"].append(altered["changes"][0])
        with pytest.raises(ValueError):
            check(altered,ev["identity"]["spec"],ev,ev["identity"]["weights"])
    notes["passes"][0]["counts"]["loss"] += 1
    with pytest.raises(ValueError):
        check(notes,ev["identity"]["spec"],ev,ev["identity"]["weights"])


def test_show_all_opponents_and_hold_separate_pass_counts(recorded):
    from go_study.match_report import figure, report

    _,space,ev = recorded
    notes = {}
    for g in read_lines(space.raw/"matches.jsonl.zst"):
        g["run_id"] = PILOT.run_id
        note_game(notes,g)
    row = {"id":"dev-scripted-test","kind":"development","evaluation":ev,"paired":notes}
    display = report(row)
    assert notes["prompt"] in display
    assert display.index("Search | start")<display.index("Direct | start")
    for mode in ("Search","Direct"):
        for stage in ("start","final"):
            for name in ev["identity"]["settings"]:
                assert display.count(f"| {mode} | {stage} | {name} |")==1
    assert "hypothetical" in display
    assert "legal placement" in display
    from go_study.match_report import overview

    brief = overview(notes,ev)
    assert "Search" in brief and "Direct" in brief and "White" in brief and "Black" in brief
    for mode in ("puct","direct"):
        for stage in ("start","final"):
            rows = [r for r in notes["behavior"] if r["mode"]==mode and r["checkpoint"]==stage]
            for side in ("black","white"):
                numerator = sum(r[side]["early_passes"] for r in rows)
                denominator = sum(r[side]["early"] for r in rows)
                assert f"{numerator}/{denominator}" in brief
    assert display.count("| Tactical |")==4
    image = figure(row)
    assert image.width==1440 and image.height>900


def test_ignore_an_opponents_earlier_winning_pass_and_rescore_qwen_only():
    # White declines an immediate win. Several turns later Black actually wins.
    moves = [49,0,1,49,7,49,49]
    g = {"mode":"direct","checkpoint":"final","opponent":"uct","color":-1,"size":7,
         "opening_id":1,"moves":moves,"winner":1,"points":0}
    original = deepcopy(g)
    row = {}
    replay_pilot(row,g)
    assert row["passes"][0]["counts"]["loss"]==1
    assert row["changes"][0]["ply"]==2
    assert row["changes"][0]["pass_margin"]==-9
    assert g==original
    black = {}
    replay_pilot(black,dict(g,color=1,points=1))
    assert black["passes"][0]["counts"]["taken"]==1
    assert not black["changes"]


def test_pass_counts_use_only_the_players_optional_decisions_after_the_opening():
    """A synthetic stream isolates turn ten, forced pass and the opponent's pass."""
    from go_study.paired_play import note_behavior

    notes = {}
    moves = [0,1,2,3,7,49,8,10,9,11,12,13,14,49,15,17,49,18,49,49]
    g = {"mode":"direct","checkpoint":"final","opponent":"uct","color":1,"size":7,
         "opening":moves[:4],"moves":moves}
    for side in (1,-1):
        # The final Qwen decision in each synthetic game has no possible placement.
        decisions = [{"role":"player","legal":[49] if i>=14 else [move,49] if move!=49 else [0,49]}
                     if (-1)**i==side else {"role":"uct"} for i,move in enumerate(moves[4:])]
        note_behavior(notes,dict(g,color=side,decisions=decisions))
    row, = notes["behavior"]
    assert row["games"]==2 and row["plies"]==32 and row["forced"]==2
    assert row["black"]=={"choices":7,"passes":1,"early":5,"early_passes":0}
    assert row["white"]=={"choices":7,"passes":2,"early":5,"early_passes":2}
