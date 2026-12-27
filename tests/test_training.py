"""Stage boundaries use a scripted actor and an arithmetic optimizer, never pretrained models."""
from dataclasses import replace

import numpy as np
import pytest

from go_study.calibration import budget, development
from go_study.records import read_json, read_lines
from go_study.scripted import Quiet, Scripted
from go_study.training import Runner, Spec, Workspace, samples


def test_timing_boundary_and_rounding():
    """Board selection consumes time and example counts only. No score input exists."""
    data = [{"seconds": t, "examples": 960} for t in (1080,1800,1200)]
    assert budget({9:data}) == (9,960)
    data[-1] = {"seconds": 1801, "examples":960}
    assert budget({9:data}) is None
    assert budget({9:data,7:data}) == (7,896)
    tiny = [{"seconds": 10000, "examples": 64}]*3
    assert budget({9:tiny,7:tiny}) == (7,64)


def setup_run(folder, interrupt=None):
    """Keep test state under pytest's temporary directories."""
    spec = Spec(development("post", "A", 0, "mock"), 7, 64, blocks=2, parallel=8, micro=4, trials=2)
    space = Workspace(folder/"results", folder/"work")
    runner = Runner(spec, Scripted(), Quiet(), space)
    if interrupt:
        def fail(stage):
            if stage == interrupt:
                # Exercise a mid-ply or post-step checkpoint, not only redoing work since start.
                runner.save()
                raise InterruptedError(stage)
        runner.hook = fail
    return runner


@pytest.mark.parametrize("stage", ["move", "update", "block"])
def test_restart_matches_fresh_run(tmp_path, stage):
    reference = setup_run(tmp_path/"ref")
    expected = reference.run()
    with pytest.raises(InterruptedError):
        setup_run(tmp_path/"interrupted", stage).run()
    actual = setup_run(tmp_path/"interrupted")
    observed = actual.run()
    assert expected["updates"] == observed["updates"] == 2
    assert expected["examples"] == observed["examples"] == 128
    assert actual.player.counter == reference.player.counter == 2
    for block in (1,2):
        a,b = reference.space, actual.space
        assert list(read_lines(a.games(block))) == list(read_lines(b.games(block)))
        assert read_json(a.selected(block)) == read_json(b.selected(block))
        assert len(set(read_json(a.selected(block)))) == 64
    resumed = setup_run(tmp_path/"interrupted")
    assert resumed.run()["updates"] == 2


def test_forged_target_refused(tmp_path):
    runner = setup_run(tmp_path)
    runner.run()
    games = list(read_lines(runner.space.games(1)))
    ids = read_json(runner.space.selected(1))
    records = samples(games, ids, "pure")
    assert all(abs(sum(x["target"])-1)<1e-6 for x in records)
    for game in games:
        for i, decision in enumerate(game["decisions"]):
            decision["source"] = "teacher"
    with pytest.raises(ValueError):
        samples(games, ids, "pure")
    with pytest.raises(ValueError):
        samples(games, [ids[0],ids[0]], "pure")


def test_pure_run_rejects_mismatched_budget(tmp_path):
    runner = setup_run(tmp_path)
    runner.run()
    spec = replace(runner.spec, volume=128)
    with pytest.raises(ValueError):
        Runner(spec, Scripted(), Quiet(), runner.space).run()


def test_gumbel_labels_are_distributions(tmp_path):
    setup = setup_run(tmp_path)
    spec = replace(setup.spec, job=replace(setup.spec.job, search="gumbel", arm="G"))
    runner = Runner(spec, Scripted(), Quiet(), setup.space)
    summary = runner.run()
    from go_study.audit import examples

    for block in summary["blocks"]:
        # Runs the independent root verifier on both a start and an updated scripted actor.
        assert len(examples(setup.space.raw,block["block"],block))==spec.volume
    for game in read_lines(setup.space.games(1)):
        assert all(np.isclose(sum(row["target"]), 1) for row in game["decisions"])
