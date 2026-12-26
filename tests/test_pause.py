"""A requested stop must save a real training or evaluation cursor and never auto-restart."""
import pytest

from go_study.calibration import development
from go_study.evaluation import Evaluator
from go_study.records import Journal, read_json, request_pause
from go_study.scripted import Quiet, Scripted
from go_study.training import Runner, Spec, Workspace


def test_pausing_a_move_preserves_the_updated_actor_and_progress(tmp_path):
    root,space = tmp_path/"logs",Workspace(tmp_path/"data",tmp_path/"work")
    job = development("post","A",1,"pause")
    spec = Spec(job,7,64,blocks=2,parallel=8,trials=2)
    with Journal(job.run_id,root) as journal:
        journal.emit("starting",phase="training",settings={"job":{"run_id":job.run_id}})
        with pytest.raises(ValueError):
            request_pause("different",root)
        runner = Runner(spec,Scripted(),journal,space)
        def after_step(stage):
            if stage=="update":
                request_pause(job.run_id,root)
        runner.hook = after_step
        runner.run()
        pytest.fail("A pause must exit the worker")
    live = read_json(root/"live.json")
    assert "paused" in live and "error" not in live
    assert live["checkpoint"]["updates"]==1
    assert not (space.raw/"training.json").exists()
    with pytest.raises(ValueError):
        request_pause(job.run_id,root)
    summary = Runner(spec,Scripted(),Quiet(),space).run()
    assert summary["updates"]==2 and summary["reset_count"]==1


def test_pause_saves_partial_matches_without_awarding_points(tmp_path):
    class Opponent:
        def play(self,name,states,seeds):
            return [(s.pass_move,{}) for s in states]

    root,space = tmp_path/"logs",Workspace(tmp_path/"data",tmp_path/"work")
    job = development("post","A",1,"pause")
    spec = Spec(job,7,64,parallel=8,trials=2)
    player = Scripted()
    for name in ("start","final"):
        player.export(space.weights(name))
    with Journal(job.run_id+"-evaluation",root) as journal:
        journal.emit("starting",phase="evaluation",settings={"job":{"run_id":job.run_id}})
        request_pause(job.run_id,root)
        runner = Evaluator(spec,player,Opponent(),journal,space)
        runner.run()
        pytest.fail("A pause must exit the evaluator")
    assert "paused" in read_json(root/"live.json")
    assert runner.active.exists() and not (space.raw/"evaluation.json").exists()
    summary = Evaluator(spec,player,Opponent(),Quiet(),space).run()
    assert summary["executed"]==summary["scheduled"]==192
