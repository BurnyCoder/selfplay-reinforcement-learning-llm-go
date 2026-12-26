"""A valid game stream must not be enough to publish altered panel or threshold statistics."""
from copy import deepcopy

import pytest

from go_study.analysis import check_panel_summary
from go_study.calibration import development
from go_study.evaluation import Evaluator, audit_match
from go_study.evidence import audit_evaluation
from go_study.records import read_lines, write_json
from go_study.scripted import Quiet, Scripted
from go_study.training import Spec, Workspace


def test_reconstruct_scores_and_exclusions_including_outcomes(tmp_path):
    class Passing:
        def play(self,name,states,seeds):
            return [(s.pass_move,{"fixture":"always pass"}) for s in states]

    job = development("post","A",0,"scripted")
    spec = Spec(job,7,64,parallel=8,trials=2,blocks=1)
    player = Scripted()
    space = Workspace(tmp_path,tmp_path/"work")
    for name in ("start","final"):
        player.export(space.weights(name))
    observed = Evaluator(spec,player,Passing(),Quiet(),space).run()
    assert audit_evaluation(spec,space)==observed
    check_panel_summary(job,observed)
    altered = deepcopy(observed)
    point = altered["gains"]["direct"]["primary"]
    point["ge5"] = not point["ge5"]
    with pytest.raises(ValueError):
        check_panel_summary(job,altered)
    for field in ("draws","n","white","points","score"):
        altered = deepcopy(observed)
        altered["scores"]["direct"]["start"]["opponents"]["tactical"][field] += 1
        with pytest.raises(ValueError):
            check_panel_summary(job,altered)
    altered = deepcopy(observed)
    altered["overlap"]["remaining"] -= 1
    with pytest.raises(ValueError):
        check_panel_summary(job,altered)
    for field in ("gains","sensitivity_gains","sensitivity","overlap"):
        corrupt = deepcopy(observed)
        corrupt[field] = {}
        write_json(tmp_path/"evaluation.json",corrupt)
        with pytest.raises(ValueError):
            audit_evaluation(spec,space)
    game = next(read_lines(tmp_path/"matches.jsonl.zst"))
    for name,new in (("seed",0),("source","pure")):
        bad = deepcopy(game)
        bad["decisions"][0][name] = new
        with pytest.raises(ValueError):
            audit_match(bad)
    with pytest.raises(ValueError):
        audit_match(game,verify_opponents=True)
