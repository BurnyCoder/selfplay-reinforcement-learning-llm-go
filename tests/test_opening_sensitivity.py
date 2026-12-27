"""Check exact within-length resampling on a case small enough for enumeration."""
from itertools import product

import pytest

from go_study.opening_sensitivity import band, paired


def test_percentiles_agree_with_full_enumeration():
    """Each tuple contains a single length group. Pair differences may be negative."""
    groups = [[-1,2,-2],[0,2,4]]
    # With replacement there are 3^3 × 3^3 equally likely ordered bootstrap samples.
    totals = sorted(sum(a+b) for a,b in product(*(product(g,repeat=len(g)) for g in groups)))
    assert len(totals)==729
    assert band(groups)==pytest.approx((100*totals[18]/24,100*totals[710]/24))


def test_keep_color_pairs_modes_and_depths_together():
    """Correlated results at a given opening must cancel when subtracting modes."""
    d = {"openings":[[0]*i for i in [4,4,6,6]],"games":[]}
    for mode,c,i in product(["puct","direct"],[1,-1],range(4)):
        d["games"].append({"mode":mode,"color":c,"opening_id":i,"points":float(c==1 or i==0)})
    result = paired(d)
    assert result["puct"]==result["direct"]==(62.5,50.,75.)
    assert result["difference"]==(0.,0.,0.)
    # Move the second Black win in direct play to a draw. The paired difference is in points.
    d["games"][9]["points"] = .5
    assert paired(d)["difference"]==(6.25,0.,12.5)
    d["games"].pop()
    with pytest.raises(ValueError,match="pair"):
        paired(d)


def test_one_color_per_opening_cannot_imply_extra_independent_games():
    """Each two-game cluster is constant even though the game outcomes differ."""
    assert band([[2,2],[2,2]])==(50.,50.)
    assert band([[0]*4 for _ in range(4)])==(0.,0.)
    assert band([[4]*4 for _ in range(4)])==(100.,100.)
