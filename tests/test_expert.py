"""Check teacher semantics without evaluating a network or using a study position."""
from dataclasses import replace

import numpy as np
import pytest

from go_study.calibration import development
from go_study.expert import Instructor
from go_study.go import State, replay
from go_study.katago import decode, query
from go_study.records import read_json, read_lines
from go_study.rollout import samples
from go_study.scripted import Quiet, Scripted
from go_study.training import Runner, Spec, Workspace


def response():
    return {"id":"1","turnNumber":2,"isDuringSearch":False,
            "rootInfo":{"visits":8,"currentPlayer":"B"},
            "moveInfos":[{"move":"pass","edgeVisits":2,"visits":50,"order":1},
                         {"move":"J9","edgeVisits":5,"visits":5,"order":0}]}


def test_full_history_and_distinct_edge_counts():
    s = replay(9,[0,81])
    q = query(s,8,"1")
    assert q["komi"]==7 and q["rules"]=="tromp-taylor" and q["moves"]==[["B","A1"],["W","pass"]]
    result = decode(s,q,response())
    assert result["move"] == 80 and result["target"][81] == pytest.approx(2/7)
    assert result["target"][0] == 0 and result["root_visits"]==8 and result["support"]==7
    for changes in ({"turnNumber":1},{"id":"2"},{"warning":"override"},{"isDuringSearch":True},
                    {"moveInfos":[]},{"rootInfo":{"visits":9,"currentPlayer":"B"}}):
        with pytest.raises(ValueError):
            decode(s,q,{**response(),**changes})
    for change in ({"move":"A1"},{"move":"J9"},{"isSymmetryOf":"C3"},
                   {"edgeVisits":-2},{"edgeVisits":float("nan")}):
        invalid = response()
        invalid["moveInfos"][0].update(change)
        with pytest.raises(ValueError):
            decode(s,q,invalid)


class Teacher:
    role = "teacher"
    def __init__(self):
        self.identity = {"network":"fake"}
        self.calls = 0

    def batch(self, states, visits, seeds):
        self.calls += len(states)
        assert visits == 64 and len(seeds) == len(states)
        return [{"target":np.eye(1,s.pass_move+1,s.pass_move)[0].tolist(),
                 "move":s.pass_move, "support":63, "root_visits":64} for s in states]


def test_relabel_only_selected_same_positions(tmp_path):
    parent = development("post","A",2,"test")
    child = replace(development("post","C",2,"test"),parent_games=parent.run_id)
    original, new = [Workspace(tmp_path/x, tmp_path/x/"local") for x in ("a","c")]
    spec = Spec(parent,7,64,blocks=1,parallel=10,trials=2)
    Runner(spec,Scripted(),Quiet(),original).run()
    teacher = Teacher()
    inst = Instructor(teacher,tmp_path/"pools",lambda job:original)
    Runner(replace(spec,job=child),Scripted(),Quiet(),new,inst).run()
    ids = read_json(new.selected(1))
    assert teacher.calls == 64 and ids == read_json(original.selected(1))
    before = samples(read_lines(original.games(1)),ids,"pure")
    after = samples(read_lines(new.games(1)),ids,"relabel")
    assert [(r["prompt"],r["outcome"]) for r in before] == [(r["prompt"],r["outcome"]) for r in after]
    assert all(r["target"][-1] == 1 for r in after)
    assert any(r["target"][-1] != 1 for r in before)
    with pytest.raises(ValueError):
        samples(read_lines(new.games(1)),ids,"pure")


def test_teacher_games_shared_across_interfaces_and_initializations(tmp_path):
    teacher = Teacher()
    inst = Instructor(teacher,tmp_path/"pools")
    shared = []
    for arm,start in (("E","post"),("F","base")):
        spec = Spec(development(start,arm,3,"test"),7,64,blocks=2,parallel=8,trials=2)
        here = Workspace(tmp_path/arm,tmp_path/arm/"local")
        Runner(spec,Scripted(),Quiet(),here,inst).run()
        shared.append((list(read_lines(here.games(1))),read_json(here.selected(1))))
        assert all(g["source"]=="pure" for g in read_lines(here.games(2)))
    assert shared[0] == shared[1] and teacher.calls == 64
    games,ids = shared[0]
    assert all(g["moves"] == [State(7).pass_move]*2 and g["winner"]==-1 for g in games)
    assert all(row["target"][-1] == 1 for row in samples(games,ids,"imitate"))
