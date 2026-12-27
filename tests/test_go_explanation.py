"""A displayed position must not imply a previous pass or a non-existent stone."""
import pytest

from go_study.az_tokens import Codec, question
from go_study.go import State, replay
from go_study.records import read_json
from go_study.registry import RESULTS


def test_facts_distinguish_a_new_game_from_a_pass():
    start = State(9)
    first,passed = question(start),question(start.play(81))
    assert "Black moves first" in first and "No move has been played" in first
    assert "Black passed" in passed and "White to play" in passed
    for q in (first,passed):
        assert "entire board is empty" in q and "White receives 7 extra points" in q
        assert "why" in q and "English" in q and "Go" in q
        assert "short" not in q and "word" not in q and "sentence" not in q
    assert "undo" not in first
    with pytest.raises(ValueError):
        question(start.play(81).play(81))


def test_exact_stones_after_capture_and_recent_change():
    s = replay(9,[1,0,9])
    text = question(s)
    assert "Black stones (2): bi ah" in text
    assert "White stones (0): none" in text and "Black played ah" in text
    assert "Oai" in text and ".ah" in text and "White to play" in text
    assert "column" in text and "row" in text
    # The model generates the explanation after the literal label. Never prefill strategy.
    assert Codec().prefix(s).endswith("Reason:")


def test_pinned_tokenizer_does_not_merge_newline_in_archived_diagram():
    codec = Codec()
    for tail in "XO.":
        line = "e . . . . . . . . "+tail+"\n"
        ids = codec.ids(line)
        assert len(ids)==11
        assert [codec.decode([x]) for x in ids[-2:]]==[" "+tail,"\n"]


def test_failed_sampling_is_not_a_completed_turn():
    from go_study.az_greedy import sampled

    raw = read_json(RESULTS/"checks"/"language-sampling.json")
    s = sampled(raw)
    assert s["unfinished"]==4 and s["length"]==268
    assert "checkmate" in s["reason"] and "empty" in s["check"]
    raw["explaining"]["tokens"][0][24] = 4
    with pytest.raises(ValueError):
        sampled(raw)
