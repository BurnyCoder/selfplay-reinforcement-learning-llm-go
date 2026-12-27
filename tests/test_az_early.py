"""Self-play before AdamW. Check the score sign and avoid the inference that prose was correct."""
from copy import deepcopy

import pytest

from go_study.az_early import early
from go_study.az_report import SCHEDULE
from go_study.records import read_json


def test_report_every_game_at_the_scheduling_boundary_both_perspectives():
    record = read_json(SCHEDULE)
    episodes = early(record)
    assert len(episodes)==sum("winner" in g for g in record["games"])==2
    assert {e["winner"] for e in episodes}=={"Black","White"}
    for e in episodes:
        assert e["last"]["score"]>0 and e["prior"]["score"]<0
        assert e["last"]["actor"]==e["winner"] and e["prior"]["actor"]!=e["winner"]
        assert e["prior"]["board"]==e["last"]["board"]
        assert e["last"]["q"]==1 and e["last"]["visits"]==e["last"]["budget"]
        assert e["last"]["answer"]==record["games"][e["game"]]["decisions"][-1]["text"]["reason"]


@pytest.mark.parametrize("field",["q","reason","margin","winner"])
def test_verify_the_terminal_outcome_prompt_and_expected_search_value(field):
    data = deepcopy(read_json(SCHEDULE))
    g = next(g for g in data["games"] if "winner" in g)
    if field in g:
        g[field] *= -1
    elif field=="q":
        g["decisions"][-1]["q"][-1] *= -1
    else:
        g["decisions"][-1]["text"]["reason"] = "Very plausible explanation."
    with pytest.raises(ValueError):
        early(data)

def test_escape_answers_without_losing_trailing_spaces_or_leaving_executable_markup():
    from html import unescape

    from go_study.az_report import verbatim

    answer = "\nA line.  \n<pre> next & more\t \n\nDone  "
    text = verbatim(answer)
    assert unescape(text)==answer
    assert "<pre>" not in text and all(s==s.rstrip() for s in text.splitlines())
