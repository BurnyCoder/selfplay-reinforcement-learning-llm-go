"""Independently enumerate assignment and stage boundaries before building the runner."""
from dataclasses import replace

import pytest

from go_study.registry import DESIGN, check_jobs, jobs, next_job


def test_preregistered_cross_product():
    """Random controls are shared once. The two sets of 116 have different membership."""
    rows = jobs()
    expected = {(start, arm, i) for start in ("post", "base", "random")
                for arm in ("AX" if start == "random" else "ABCDEFGHX")
                for i in range(1, 19 if start != "random" and arm == "A" else 9)}
    assert {(j.start, j.arm, j.seed_index) for j in rows} == expected
    assert [j.run_id for j in rows[:2]] == ["post-A-01", "base-A-01"]
    assert sum(j.games for j in rows) == 582656
    assert sum(j.block_one == "pure" for j in rows) == sum(j.interim_games > 0 for j in rows) == 116
    assert sum(j.block_one == "pure" and j.interim_games > 0 for j in rows) == 52
    assert all(j.seed not in DESIGN["development"] for j in rows)
    assert rows[36].parent_games == "post-A-01"


@pytest.mark.parametrize("cut", [0, 1, 36, 48, 59, 60, 120, 140, 159, 160, 179, 180])
def test_release_fences(cut):
    """Restart from receipts. A missing review or missing pair must block later seeds."""
    rows = jobs()
    completed = {j.run_id for j in rows[:cut]}
    assert next_job(completed) == (rows[cut] if cut < len(rows) else None)
    if cut > 1:
        with pytest.raises(ValueError):
            next_job(completed - {rows[0].run_id})


def test_tampered_register():
    """Moving a later seed forward, duplicating a run and changing a source all fail."""
    rows = jobs()
    for changed in (rows[60], rows[1], replace(rows[0], block_one="relabel"),
                    replace(rows[0], seed=DESIGN["development"][0])):
        with pytest.raises(ValueError):
            check_jobs([changed, *rows[1:]])
