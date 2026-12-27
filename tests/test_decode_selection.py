"""Require complete, reproducible diagnostic evidence before piecewise GPU execution."""
from copy import deepcopy

import pytest

from go_study.decode_check import FILE, WIDTHS
from go_study.decode_report import checked, describe
from go_study.records import read_json


def test_record_agrees_with_every_comparison():
    r = read_json(FILE)
    assert checked(r)==WIDTHS
    assert "concurrent" in describe(r)["summary"]
    for field in ("unequal_cache_tensors","different_features","max_abs","eager"):
        changed = deepcopy(r)
        changed["rows"][-1]["comparisons"][-1][field] += 1
        with pytest.raises(ValueError):
            checked(changed)
    changed = deepcopy(r)
    changed["input"] = "1"*64
    with pytest.raises(ValueError):
        checked(changed)


def test_partial_results_never_qualify():
    r = read_json(FILE)
    r["rows"][0]["comparisons"].pop()
    with pytest.raises(ValueError):
        checked(r)
