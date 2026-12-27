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
