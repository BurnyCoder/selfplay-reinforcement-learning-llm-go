"""Token accounting counts a cached request once per player and input, with no truncation."""
import pytest

from go_study.az_depth import response_counts, tally


def test_separate_checkpoints_deduplicate_inputs_and_exclude_end_markers():
    seen = {}
    a = {"prompt":"new A","tokens":[5,7,9]}
    b = {"prompt":"new B","tokens":[4,3,7,9]}
    tally(seen,"player",[a,a,b])
    tally(seen,"start",[a])
    assert response_counts(seen)=={"inputs":3,"length_sum":7,"median_length":2,"maximum_length":3}
    with pytest.raises(ValueError):
        tally(seen,"player",[dict(a,tokens=[8,7,9])])
