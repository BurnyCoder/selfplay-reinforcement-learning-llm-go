"""Exercise the actual CLI's decision boundaries without downloading or running a model."""
import json

import pytest

from go_study.calibration import development
from go_study.cli import main
from go_study.phases import load_spec, pilot_spec, require_release
from go_study.records import write_json
from go_study.registry import DESIGN
from go_study.training import Workspace


def test_pilot_order_and_blinded_choice(tmp_path):
    def locate(job):
        return Workspace(tmp_path/job.run_id,tmp_path/job.run_id/"work")
    first = pilot_spec("time",locate)
    assert first.job.start=="post" and first.job.search=="puct" and first.job.arm=="A"
    assert (first.size,first.trials,first.parallel,first.volume,first.blocks) == (9,16,16,0,3)
    with pytest.raises(ValueError):
        pilot_spec("main",locate)
    for n in (9,7):
        spec = pilot_spec("time",locate)
        assert spec.size == n and spec.job.seed in DESIGN["development"]
        data = {"blocks":[{"seconds":1801,"examples":960,"outcome":"forbidden"}]*3}
        write_json(locate(spec.job).raw/"training.json",data)
    main_run = pilot_spec("main",locate)
    assert main_run.size==7 and main_run.volume==896 and main_run.blocks==16
    assert main_run.job.seed != first.job.seed
    with pytest.raises(ValueError):
        pilot_spec("time",locate)


def test_release_guard(tmp_path):
    receipt = tmp_path/"release.json"
    with pytest.raises(RuntimeError):
        require_release("a",receipt,"123")
    write_json(receipt,{"github":"123","pages":"123","hub":"hash","stage":"a","verified":True})
    require_release("a",receipt,"123")
    for stage,sha in (("b","123"),("a","456")):
        with pytest.raises(RuntimeError):
            require_release(stage,receipt,sha)


def test_public_commands(tmp_path,capsys):
    main(["plan"])
    assert json.loads(capsys.readouterr().out)["jobs"]==180
    main(["check","--folder",str(tmp_path)])
    transcript = capsys.readouterr().out
    assert "scripted" in transcript and '"event":"update"' in transcript
    assert "scripted" in load_spec(tmp_path/"results").job.run_id
    assert (tmp_path/"results"/"matches.jsonl.zst").is_file()
    assert (tmp_path/"logs"/"live.json").is_file()


def test_training_path_forbids_direct_decisions():
    from dataclasses import replace

    from go_study.training import Spec

    fake = replace(development("post","A",0,"invalid"), search="direct")
    with pytest.raises(ValueError):
        Spec(fake,9,64)
