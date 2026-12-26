"""Fixtures guard against treating games as training seeds or cherry-picking matches."""
import pytest

from go_study.analysis import aggregate, bootstrap, decision, gains, panels


def test_exact_counts_and_no_early_verdict():
    assert decision([True]*3)["p"] is None
    assert decision([True]*12+[False]*6)["p"] > 0.05
    report = decision([True]*13+[False]*5)
    assert report["p"] == pytest.approx(.04812622, abs=1e-7)
    assert report["interval"] == pytest.approx([.4652,.9031], abs=.0001)
    assert decision([False]*17)["bounds"] == [0,1]
    with pytest.raises(ValueError):
        decision([True]*19)


def test_gain_grids_and_paired_resampling():
    win = gains({"primary":100/256*100},{"primary":113/256*100})["primary"]
    assert win["ge5"] and win["positive"] and not win["ge10"]
    assert not gains({"primary":0},{"primary":12.5/256*100})["primary"]["ge5"]
    assert bootstrap([2,4,3],[1,3,2])["interval"] == [1,1]
    with pytest.raises(ValueError):
        bootstrap([1,2],[0])


def test_panels_weight_katago_once_and_validate_pairing():
    keys = ["tactical","uct","uniform","eye","kata8","kata64"]
    values = dict(zip(keys,[100,0,50,50,0,0],strict=True))
    assert panels(values) == {"primary":50,"four":50,"five":40}
    plan = [{"match_seed":2*i+(c==1),"opponent":k,"color":c,"opening_id":0}
            for i,k in enumerate(keys) for c in (-1,1)]
    rows = [dict(g,points=values[g["opponent"]]/100) for g in plan]
    assert aggregate(rows,plan)["panels"] == panels(values)
    assert aggregate(rows,plan,{0})["panels"] == {}
    for bad in (rows[:-1],rows+[rows[0]],rows[:-1]+[rows[0]],rows[:-1]+[dict(rows[-1],points=2)]):
        with pytest.raises(ValueError):
            aggregate(bad,plan)
