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
