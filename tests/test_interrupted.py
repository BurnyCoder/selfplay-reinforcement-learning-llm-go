"""The earlier run ended before any optimizer step. It has no strength estimate."""
import copy

import pytest

from go_study.az_interrupted import FILE, describe
from go_study.records import read_json
from go_study.verbal import NAME


def test_capped_run_is_an_interruption_only():
    data = read_json(FILE)
    result = describe(data)
    assert data["id"]!=NAME
    assert result["count"]==44 and result["hit"]==44
    assert result["completed"]==5 and result["started"]==16
    assert "A1" in result["summary"] and "0 optimizer" in result["summary"]
    broken = copy.deepcopy(data)
    broken["games"][0]["decisions"][0]["visits"][0] += 1
    with pytest.raises(ValueError):
        describe(broken)
    with pytest.raises(ValueError):
        describe({**data,"updates":1})
