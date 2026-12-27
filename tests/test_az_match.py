"""Opening, score and interval tests. No access to live actors or training jobs."""
import numpy as np
import pytest

from go_study.az_match import bank_for, interval, plan, qualify, summary
from go_study.go import replay
from go_study.openings import bank, family
from go_study.registry import DESIGN


def test_disjoint_new_sets_and_symmetric_pairs():
    legacy = {family(replay(9,h)) for rows in bank(9) for h in rows}
    previous = set(legacy)
    for label,count in [("primary",16),("repeat",16),("uniform",8)]:
        histories = bank_for(label)
        assert len(histories)==count
        keys = {family(replay(9,h)) for h in histories}
        assert len(keys)==count and not keys&previous
        previous |= keys
        for length in DESIGN["evaluation"]["lengths"]:
            assert sum(len(h)==length for h in histories)==count//4
        a,b = plan(label)
        assert all(g["color"]==1 for g in a) and all(g["color"]==-1 for g in b)
        assert [x["opening"] for x in a]==[x["opening"] for x in b]
        assert all(x["opponent"]==("uniform" if label=="uniform" else "start") for x in a)


def test_require_wins_not_points_and_stratify_by_opening():
    rows = [dict(g,points=(g["color"]==1)*.5+.5) for side in plan("primary") for g in side]
    r = summary(rows,[])
    assert r["points"]==24 and r["wins"]==16 and r["draws"]==16 and not qualify(r)
    assert r["interval"] == [.75,.75]
    rows[16]["points"] = 1.
    assert qualify(summary(rows,[]))
    assert summary(rows,[0])["games"]==30
    with pytest.raises(ValueError):
        summary(rows[:-1],[])
    # Both colors are correlated and have to be resampled together across the two exports.
    paired = np.array([-.5,.5]*4)
    assert interval(paired,2)==interval(paired.copy(),2)
    assert interval(np.repeat([0.,.5,1.,.5],4),4)==[.5,.5]
    assert interval(np.zeros(8),2)==[0.,0.]
