"""Regression checks for the first retained uncapped probability block, before any match."""
from copy import deepcopy

import pytest

from go_study import az_first
from go_study.records import read_json
from go_study.verbal import NAME


def test_observation_is_separate_from_play():
    first = read_json(az_first.path(NAME))
    az_first.validate(first)
    case = az_first.occupied(first)
    assert "G3" in case and "D2" in case and "gg" in case
    black = first["observed"]["examples"]["-1"]
    # A model can write an illegal recommendation. Search must not visit it.
    black["visits"][first["observed"]["examples"]["1"]["move"]] = 1
    with pytest.raises(ValueError):
        az_first.occupied(first)


def test_timing_and_complete_text():
    first = read_json(az_first.path(NAME))
    text = az_first.summary(first)
    assert "7,902" in text and "1,161,911" in text and "280/284" in text
    rows = first["microbatches"]
    rows[0]["examples"] = []
    with pytest.raises(ValueError):
        az_first.validate(first)


def test_cannot_rewrite_first_block_during_release():
    first = read_json(az_first.path(NAME))
    full = deepcopy(first)
    full["reload"] = {"exports":first["exports"]}
    full["audit"] = {"changes":{"first":first["changes"]}}
    # Later blocks can change the sample of displayed positions.
    full["observed"]["examples"] = {}
    az_first.validate(first,full)
    full["training"]["metrics"][0]["loss"] += 0.1
    with pytest.raises(ValueError):
        az_first.validate(first,full)
