"""Tests for the pilot value comparison. No inference from trained models."""
from dataclasses import asdict

import numpy as np
import pytest

from go_study.go import State, replay
from go_study.rollout import record
from go_study.search import Node, Tree, backup
from go_study.value_check import PILOT, block_errors, completed, root_mean


def test_reconstruct_multilevel_node_mean():
    """The search backs up returns along actual traversals. Reconstruct only from saved root fields."""
    state = State(7)
    root = Node(state,np.linspace(-.2,.2,50),-.63)
    tree = Tree(root,124,"puct",True,16)
    for i in range(tree.trials):
        child,path = tree.descend()
        parent,index = path[-1]
        node = Node(child,np.zeros(50),(.45 if i%2 else -.86))
        parent.children[index] = node
        tree.evaluations += 1
        backup(path,node.value)
    d = record(tree.decide(),state)
    assert len(root.children)<root.count
    assert root_mean(d)==pytest.approx(root.mean,abs=1e-14)
    assert root_mean(d)!=pytest.approx(np.mean(root.q[root.visits>0]))


@pytest.mark.parametrize("change",[{"value":float("nan")},{"q":[1.,.1]},{"q":[1.01,0.]},
                                   {"q":[0.]},{"q":[float("nan"),0.]},{"value":-1.1}])
def test_bad_root_estimates_fail_closed(change):
    with pytest.raises(ValueError,match="root"):
        root_mean({"value":.25,"visits":[16,0],"q":[1.,0.],**change})


def game(moves,values):
    """Use actual signed Tromp–Taylor outcomes for the tests of averaging and color."""
    end = replay(7,moves)
    return {"size":7,"moves":moves,"margin":end.margin,"winner":end.winner,
            "decisions":[{"value":v,"q":[-v],"visits":[16]} for v in values]}


def test_signs_game_weighting_forced_passes_and_draw():
    short = game([49,49],[-1.,1.])
    longer = game([0,49,49],[0.,0.,0.])
    moves = [a for i in range(9) for a in (i,49)]+[9,48,49,49]
    draw = game(moves,[0.]*10+[1.]*12)
    d = block_errors([short,longer,draw])
    assert (d["black"],d["white"],d["draws"],d["two_pass_games"])==(1,1,1,1)
    assert d["positions"]==27 and d["opening_positions"]==15
    assert d["zero"]==d["color"]==pytest.approx(2/3)
    assert d["all"]["network"]==pytest.approx((1+12/22)/3)
    assert d["opening"]["network"]==pytest.approx(1/3)
    assert d["opening"]["search"]==pytest.approx(((1+15/17)**2+1)/3)
    assert block_errors([short,short,longer])["color"]==pytest.approx(8/9)
    with pytest.raises(ValueError,match="outcome"):
        block_errors([dict(longer,winner=-1)])


def test_immediate_terminal_pass_values_and_unvisited_actions():
    from go_study.value_check import pass_counts

    # B passes, W declines an immediate win, B passes and now W takes the win.
    g = game([49,0,49,49],[0.]*4)
    g["id"] = "mock"
    for i,d in enumerate(g["decisions"]):
        d.update(q=[0.]*50,visits=[0]*50,legal=[0,49],policy=[.98]+[0]*48+[.02])
        if i==3:
            d["q"][-1] = 1.
            d["visits"][-1] = 16
    seen = pass_counts([g])
    assert seen["win"]=={"opportunities":2,"visited":1,"played":1,"forced":0}
    assert seen["loss"]["played"]==0
    assert seen["first"]["delayed"]==1 and sum(seen["first"].values())==1
    assert seen["example"]["ply"]==2
    assert seen["example"]["actual"]=="A1"
    assert seen["example"]["pass_margin"]==-9
    g["decisions"][-1]["q"][-1] = -1.
    with pytest.raises(ValueError,match="terminal"):
        pass_counts([g])


def test_first_win_is_relative_to_the_eligible_mover():
    from go_study.value_check import first_win

    # White can win after an opening pass. Black later wins by surrounding the board.
    g = game([49,0,1,49,7,49,49],[0.]*7)
    assert g["winner"]==1
    assert first_win(g)==(1,-9,"loss")
    # Restricting the counterfactual to Black advances to a later opportunity.
    assert first_win(g,1)==(6,40,"taken")
    assert first_win(game([0,1,49,49],[0.]*4),1) is None


def test_report_counts_cannot_change_without_their_denominators():
    from copy import deepcopy

    from go_study.records import read_json
    from go_study.value_check import RESULT
    from go_study.value_report import check, totals

    d = read_json(RESULT)
    check(d)
    overall = totals(d)
    assert sum(overall["first"].values())==overall["games"]
    for path in (("draws",),("color",),("passes","win","visited"),("passes","first","delayed")):
        corrupt = deepcopy(d)
        row = corrupt["blocks"][0]
        for k in path[:-1]:
            row = row[k]
        row[path[-1]] = 10**6
        with pytest.raises(ValueError):
            check(corrupt)


def test_summary_counts_opening_and_overall_comparisons_separately():
    """A worse opening or a tie cannot be counted as an improvement."""
    from go_study.records import read_json
    from go_study.value_check import RESULT
    from go_study.value_report import note

    d = read_json(RESULT)
    d["blocks"] = d["blocks"][:3]
    for b,x in zip(d["blocks"],[.2,.3,.4],strict=True):
        b["opening"] = {"network":.3,"search":x}
        b["all"] = {"network":.5,"search":x}
    summary = note(d)
    assert "3 of 3" in summary and "1 of 3" in summary and "opening" in summary.lower()


def test_include_only_contiguous_committed_pilot_blocks(tmp_path):
    """A missing middle block, changed owner or swapped stream is not a partial result."""
    from go_study.records import write_json

    config = {"job":asdict(PILOT),"blocks":3,"trials":16}
    write_json(tmp_path/"config.json",config)
    write_json(tmp_path/"timing-01.json",{"block":1,"source":"pure"})
    assert len(completed(tmp_path)["training"]["blocks"])==1
    write_json(tmp_path/"timing-03.json",{"block":3,"source":"pure"})
    with pytest.raises(ValueError,match="consecutive"):
        completed(tmp_path)
    write_json(tmp_path/"timing-02.json",{"block":2,"source":"imitation"})
    with pytest.raises(ValueError,match="consecutive"):
        completed(tmp_path)
    write_json(tmp_path/"config.json",dict(config,job=dict(config["job"],seed=50)))
    with pytest.raises(ValueError,match="pilot"):
        completed(tmp_path)
