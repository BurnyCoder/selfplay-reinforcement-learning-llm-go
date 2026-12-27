"""Only combine independent colors in the uniform panel. Preserve game order and random streams."""
from dataclasses import asdict

import pytest

from go_study.az_match import batches, plan
from go_study.az_model import specification
from go_study.evaluation import Evaluator, Opponents, audit_match
from go_study.progress import snapshot, status_text
from go_study.scripted import Quiet, Scripted
from go_study.training import Workspace
from go_study.verbal import DIGIT_RUN, NAME


@pytest.mark.parametrize("run",[NAME,DIGIT_RUN])
def test_equal_games_and_streams_across_batch_change(run):
    for label in ("primary","repeat","uniform"):
        groups = batches(label,run)
        sides = plan(label,run)
        assert [x for group in groups for x in group] == sides[0]+sides[1]
        assert [len(g) for g in groups]==([16] if label=="uniform" else [16,16])
        assert groups==[sides[0]+sides[1]] if label=="uniform" else groups==sides


def test_identical_board_histories_with_real_uniform_and_scripted_search(tmp_path):
    """Test both schedules using a deterministic CPU fixture with the actual uniform opponent."""
    spec = specification()
    def games(label,groups):
        space = Workspace(tmp_path/label,tmp_path/label/"cursor")
        with Opponents() as bots:
            ev = Evaluator(spec,Scripted(),bots,Quiet(),space)
            ev.scheduled = sum(map(len,groups))
            rows = []
            for group in groups:
                rows.extend(ev.batch(group,"alphazero","final",lambda _:None))
            assert ev.done==ev.scheduled
            for row in rows:
                audit_match(row,verify_opponents=True)
                row.pop("batch")
            return rows

    # Synthetic test openings leave the actual evaluation families untouched.
    sides = plan("uniform")
    for group in sides:
        for i,g in enumerate(group):
            g["opening"] = [i,9+i]
    expected = games("split",sides)
    assert games("together",[sides[0]+sides[1]]) == expected


def test_status_clears_previous_panel_and_never_exposes_early_scores():
    spec = specification()
    d = {"at":"2026-12-27T13:00:00Z","run_id":NAME+"-evaluation",
         "starting":{"settings":asdict(spec),"phase":"evaluation"},"resources":{},
         "comparison":{"sequence":9,"name":"uniform-start","checkpoint":"start","games":16},
         "move":{"sequence":6,"opponent":"start","mode":"alphazero","checkpoint":"final"},
         "matches":{"completed":32,"scheduled":32,"batch_points":12,"sequence":8}}
    row = snapshot(d)
    assert row["checkpoint"]=="start" and row["opponent"]=="uniform" and row["mode"]=="alphazero"
    assert row["completed"]==0 and row["scheduled"]==16 and "batch_points" not in row
    assert "uniform-start" in status_text(row,brief=True)
    d["matches"] = {"completed":16,"scheduled":16,"batch_points":12,"sequence":15}
    row = snapshot(d)
    assert row["completed"]==16 and row["scheduled"]==16 and "batch_points" not in row
    d["comparison"]["name"] = "unregistered"
    with pytest.raises(ValueError):
        snapshot(d)
