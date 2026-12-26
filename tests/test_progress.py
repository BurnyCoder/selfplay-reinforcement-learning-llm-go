"""Progress is dated operational evidence only. No scores may cross this boundary."""
import json

import pytest

from go_study.progress import capture, history_text, scenarios, snapshot, status_text
from go_study.records import read_json, write_json


def journal():
    """Simulate a nonterminal timing game including private and outcome fields."""
    rid = "dev-timing9-post-A-01"
    return {"at":"2026-12-26T22:15:03.000Z","run_id":rid,
            "starting":{"phase":"training","settings":{"job":{"run_id":rid,"start":"post","arm":"A"},
                "trials":16,"size":9,"volume":0,"blocks":3}},
            "resources":{"elapsed_s":96.2,"cpu_percent":25,"gpu_percent":95,"gpu_wh":1.1,
                         "logs_free_gib":400,"peaks":{"vram_mib":2270}},
            "move":{"prompt":"SECRET","ply":50,"block":2,"active":8,"value":0.84},
            "block":{"block":1,"mean_reward":-1},"checkpoint":{"block":2,"updates":21},
            "curve":[{"loss":1.4}],"collected":{"block":1,"positions":1401},"winner":1}


def test_only_dated_throughput_survives():
    row = snapshot(journal())
    assert row["updates"]==21 and row["finished"]==1 and row["block"]==2
    assert row["positions"]==0  # Do not reuse the completed group's position count.
    encoded = json.dumps(row)
    for private in ("prompt","SECRET","reward","winner","value","loss","logs_free_gib"):
        assert private not in encoded
    assert "timing" in status_text(row) and "9×9" in status_text(row)
    assert "21" in history_text([row]) and "2270" in history_text([row])
    bad = journal()
    bad["run_id"] = "other"
    with pytest.raises(ValueError):
        snapshot(bad)


def test_eval_snapshot_excludes_partial_outcomes():
    live = journal()
    live["starting"]["phase"] = "evaluation"
    live["run_id"] += "-evaluation"
    live["matches"] = {"completed":8,"scheduled":192,"batch_points":6}
    live["move"] = {"checkpoint":"final","mode":"puct","opponent":"eye","ply":4}
    row = snapshot(live)
    assert "8/192" in status_text(row) and "PUCT" in status_text(row)
    assert "batch_points" not in json.dumps(row)
    live["error"] = {"message":"SECRET"}
    assert "SECRET" not in json.dumps(snapshot(live))


def test_same_event_is_saved_once_and_rejects_rewinding(tmp_path):
    live, path = tmp_path/"live.json", tmp_path/"out.json"
    write_json(live,journal())
    capture(live,path)
    capture(live,path)
    assert len(read_json(path))==1
    write_json(live,{**journal(),"at":"2026-12-26T19:00:00.000Z"})
    with pytest.raises(ValueError):
        capture(live,path)


def test_duration_scenarios_include_all_required_complete_groups():
    groups = [{"seconds":1200,"positions":1299},{"seconds":720,"positions":960}]
    assert scenarios(1920,groups,blocks=1)==[2400,1440]
    assert scenarios(1921,groups,blocks=16)==[38400,34560]
