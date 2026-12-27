"""The active games contain real searches even before the first AdamW update."""
import pytest

from go_study.az_report import PAUSE, pause_note
from go_study.records import read_json


def test_recovery_note_checks_the_budget_and_separates_rollouts_from_updates():
    r = read_json(PAUSE)
    note = pause_note(r)
    count = sum(len(g["moves"]) for g in r["games"])
    assert f"{count:,} moves" in note and f"{count*r['config']['trials']:,} simulations" in note
    assert f"{max(r['lengths']):,} tokens" in note and "before any" in note
    r["games"][0]["decisions"][0]["visits"][0] += 1
    with pytest.raises(ValueError):
        pause_note(r)

def test_scheduling_utilization_is_based_on_real_rows_and_steps_not_gpu_counters():
    from go_study.az_report import schedule_note

    games = [{"moves":[0],"decisions":[{"visits":[2,0],"text":{"stop":"eos"}}]} for _ in range(4)]
    raw = {"config":{"parallel":4,"trials":2},"updates":0,"games":games,
           "batches":[{"ply":1,"active":4,"replays":3,
                       "groups":[{"tokens":[3,1,1,1]},{"tokens":[7,3]}]}]}
    # Eight and twelve token draws (including EOS), divided by four times twelve steps.
    assert "41.67%" in schedule_note(raw)
    raw["batches"][0]["active"] = 3
    with pytest.raises(ValueError):
        schedule_note(raw)
