"""The active batch includes finished games. Only count committed moves once."""
import json

import pytest

from go_study.az_progress import coverage
from go_study.az_report import SCHEDULE
from go_study.records import read_json


def test_progress_distinguishes_complete_games_and_ongoing_turns():
    games = read_json(SCHEDULE)["games"]
    counts = coverage(games,16)
    assert counts=={"games":16,"complete":2,"decisions":63,"simulations":1008,"usable":7}
    assert not any(word in json.dumps(counts) for word in ("winner","margin","prompt","tokens","reason"))
    assert coverage([],16)==dict.fromkeys(counts,0)


@pytest.mark.parametrize("reason",["ongoing","duplicate","search","partial","unfinished"])
def test_reject_if_the_saved_cursor_cannot_support_the_count(reason):
    games = read_json(SCHEDULE)["games"]
    if reason=="ongoing":
        next(g for g in games if "winner" not in g)["winner"]=0
    if reason=="duplicate":
        games.append(games[-1])
    if reason=="search":
        games[0]["decisions"][0]["visits"][-1] += 1
    if reason=="partial":
        games[0]["decisions"].pop()
    if reason=="unfinished":
        games[0]["decisions"][0]["text"]["stop"]="limit"
    with pytest.raises(ValueError):
        coverage(games,16)

def test_add_disjoint_training_meter_readings_once_and_leave_unavailable_values_missing():
    from go_study.az_progress import process_totals
    from go_study.verbal import NAME

    def row(minute,phase="training",state="in progress",seconds=55,wh=1):
        return {"at":f"2026-12-27T10:{minute:02d}:00Z","id":NAME,"phase":phase,"state":state,
                "resources":{"elapsed_s":seconds,"gpu_wh":wh,"peak_mib":4077+minute}}
    saved = row(2,state="paused",seconds=100,wh=1.5)
    record = [row(1),saved,row(5),row(6,seconds=110,wh=2),row(8,phase="evaluation")]
    d = process_totals(record,NAME)
    assert d=={"at":record[3]["at"],"intervals":2,"seconds":210,"gpu_wh":3.5,"peak_mib":4083}
    assert process_totals(record[:1],NAME) is None
    assert process_totals([saved,row(4,wh=None)],NAME)["gpu_wh"] is None
    # An unrecorded crash must never be treated as a measured pause or counted twice.
    assert process_totals([saved,row(3,seconds=90)],NAME) is None
    assert process_totals([saved,row(6,state="stopped with error")],NAME) is None
