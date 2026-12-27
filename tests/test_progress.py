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


def test_show_active_batch_on_first_collection_without_exposing_results():
    live = journal()
    live["starting"]["settings"].update(volume=3072,parallel=16)
    live["checkpoint"]["updates"] = 48
    live["move"]["sequence"] = 20
    active = snapshot(live)
    assert active["positions"]==0 and "8/16 games entering move 50" in status_text(active)
    assert "SECRET" not in json.dumps(active)
    # Once the complete batch is counted, a previous move must not describe a running collection.
    live["collected"] = {"block":2,"sequence":21,"positions":3011}
    assert "games entering" not in status_text(snapshot(live))
    live["move"].update(sequence=22,active=1,ply=169)
    assert "1/16 games entering move 169" in status_text(snapshot(live))
    live["move"]["active"] = "SECRET"
    assert "SECRET" not in json.dumps(snapshot(live))


def test_estimate_uses_finished_selfplay_only_and_shows_the_actual_update_budget():
    live = journal()
    live["starting"]["settings"].update(volume=3072,blocks=16)
    live["checkpoint"]["updates"] = 48
    early = snapshot(live)
    assert "48/768" in status_text(early) and "3,072/49,152" in status_text(early)
    assert "projected" not in status_text(early)
    live["collected"] = {"block":2,"positions":4386}
    assert "4,386 collected for a 3,072-position sample" in status_text(snapshot(live))
    # A previous completed teacher block does not estimate the cost of fresh games.
    live["blocks"] = [{"block":1,"seconds":999,"source":"teacher","at":live["at"]}]
    assert "projected" not in status_text(snapshot(live))
    live["blocks"].extend([{"block":2,"seconds":1800.,"source":"pure","at":"2026-12-26T22:45:03.000Z"},
                           {"block":3,"seconds":1200.,"source":"pure","at":"2026-12-26T23:05:03.000Z"}])
    live["at"] = "2026-12-26T23:10:03.000Z"
    live["block"] = live["blocks"][-1]
    live["checkpoint"].update(block=4,updates=144)
    row = snapshot(live)
    assert row["pace"]["sample"]==2
    assert row["pace"]["mean_seconds"]==1500
    assert row["pace"]["remaining_seconds"]==13*1500-300
    assert "5.33 h" in status_text(row) and "projected" in status_text(row)
    assert "SECRET" not in json.dumps(row)
    live["paused"] = {"stage":"move"}
    assert "projected" not in status_text(snapshot(live))


def test_skip_outdated_or_invalid_pace():
    live = journal()
    live["starting"]["settings"]["volume"] = 3072
    live["blocks"] = [{"block":1,"seconds":0,"source":"pure","at":live["at"]}]
    assert not snapshot(live).get("pace")
    live["blocks"][0].update(seconds=20,at="2026-12-26T20:01:00Z")
    assert not snapshot(live).get("pace")
    live["blocks"][0].update(at="2026-12-26T22:15:04Z")
    assert not snapshot(live).get("pace")
    live["checkpoint"]["updates"] = 145
    with pytest.raises(ValueError):
        snapshot(live)


def test_eval_snapshot_excludes_partial_outcomes():
    live = journal()
    live["starting"]["phase"] = "evaluation"
    live["run_id"] += "-evaluation"
    live["matches"] = {"completed":8,"scheduled":192,"batch_points":6}
    live["move"] = {"checkpoint":"final","mode":"puct","opponent":"eye","ply":4}
    row = snapshot(live)
    assert "8/192" in status_text(row) and "PUCT" in status_text(row)
    assert "batch_points" not in json.dumps(row)
    assert "final" in status_text(row) and "eye" in status_text(row)
    assert "GPU 95%" in status_text(row) and "CPU 25%" in status_text(row)
    assert "1.6 min" in status_text(row) and "GPU 95%" not in status_text(row,brief=True)
    live["move"].update(checkpoint="SECRET",opponent="SECRET")
    assert "SECRET" not in json.dumps(snapshot(live))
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


def test_evaluation_scenarios_include_only_outstanding_games_and_primary_interim_matches():
    """The pilot evaluates eight games in one batch per opponent and endpoint."""
    from go_study.progress import evaluation_time
    from go_study.registry import DESIGN, jobs

    assert not evaluation_time([])
    timings = {f"{m}-{c}-{bot}":seconds
               for m,seconds in (("puct",10),("direct",1))
               for c in ("start","final") for bot in DESIGN["evaluation"]["settings"]}
    ev = {"timings":timings,"seconds":132,"executed":192,
          "identity":{"openings":[[]]*4,"spec":{"parallel":16}}}
    pilot = {"kind":"development","blocks":[{}]*16,"evaluation":ev,"id":"dev-test"}
    assert not evaluation_time([dict(pilot,evaluation=None),dict(pilot,blocks=[{}])])
    plan = jobs()
    with_mid = next(j for j in plan if j.interim_games)
    without = next(j for j in plan if not j.interim_games)
    done = [{"kind":"study","id":j.run_id,"evaluation":{"complete":True}}
            for j in plan if j!=with_mid and j!=without]
    waiting = {"kind":"study","id":with_mid.run_id,"evaluation":None}
    result = evaluation_time([pilot,*done,waiting])
    assert result["games"]==2*3072+256
    assert result["batch_seconds"]==(2*132+2)*8
    assert result["game_seconds"]==(2*132+2)*16
    assert result["searched"]==120 and result["direct"]==12
    assert not evaluation_time([pilot,*done,dict(waiting,evaluation=ev),
                                dict(waiting,id=without.run_id,evaluation=ev)])
    with pytest.raises(ValueError,match="timing"):
        evaluation_time([dict(pilot,evaluation=dict(ev,seconds=131))])
    with pytest.raises(ValueError,match="timing"):
        evaluation_time([dict(pilot,evaluation=dict(ev,timings={}))])
