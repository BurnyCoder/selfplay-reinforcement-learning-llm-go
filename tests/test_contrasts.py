"""Independent synthetic checks for matched estimands. None of these scores is a model output."""
import numpy as np
import pytest
from scipy.stats import bootstrap as scipy_bootstrap

from go_study.analysis import EV, bootstrap, gains, study
from go_study.registry import DESIGN, jobs


def example(job):
    """Separate baseline strength, change with training and effect of search by construction."""
    scores,changes = {},{}
    for mode in ("puct","direct"):
        start = 25.0+job.seed_index+(3 if job.arm in "BDF" else 0)
        if mode=="puct":
            start += 10
        delta = (6 if job.arm in "BDF" else 1)+(2 if mode=="puct" else 0)
        panels = ("primary","four","five")
        initial = dict.fromkeys(panels,start)
        final = dict.fromkeys(panels,start+delta)
        final["five"] = start-1
        scores[mode] = {"start":{"panels":initial},"final":{"panels":final}}
        if job.interim_games and mode=="direct":
            scores[mode]["first"] = {"panels":{"primary":start+2*delta}}
        changes[mode] = gains(initial,final)
    return {"run_id":job.run_id,"scheduled":job.games,"scores":scores,"gains":changes}


def test_paired_bootstrap_matches_scipy_percentile():
    """Resample the same seed indices on both sides, never the individual games."""
    x,y = np.array([3,5,7,3,7,8,7,4]),np.array([3,2,1,1,1,7,6,6])
    ref = scipy_bootstrap((x,y),lambda a,b,axis: np.mean(a-b,axis=axis),paired=True,
                          method="percentile",rng=np.random.default_rng(EV["bootstrap_seed"]),
                          n_resamples=EV["bootstrap"],confidence_level=1-EV["alpha"])
    assert bootstrap(x,y)["interval"]==pytest.approx(ref.confidence_interval)


def test_paired_ids_counts_and_held_back_intervals():
    """A missing early pair cannot be filled by a later seed or a different interface."""
    cases = {j.run_id:example(j) for j in reversed(jobs()) if j.start=="post" and j.arm in "AB"}
    cases.pop("post-B-02")
    out = study(cases)
    item = out["contrasts"]["post-B minus post-A"]
    assert item["effects"]=={} and item["missing"]==[DESIGN["seeds"][1]]
    assert len(item["per_seed"])==7
    assert [s["seed"] for s in item["per_seed"]]==item["matched"]
    assert item["per_seed"][0]["delta"]==5
    assert out["arms"]["post-B"]["counts"]["direct"]["primary"]=={"positive":7,"ge5":7,"ge10":0}
    assert out["arms"]["post-B"]["counts"]["direct"]["five"]["positive"]==0
    assert out["decisions"]["post-A"]["p"] is None
    with pytest.raises(ValueError):
        study({"dev-unregistered":next(iter(cases.values()))})


def test_each_interface_pair_has_early_and_end_changes():
    """Check all three training sources and distinguish a difference in gains from a final gap."""
    cases = {j.run_id:example(j) for j in jobs() if j.seed_index<=8 and j.arm in "ABCDEF" and j.start=="post"}
    assessed = study(cases)
    effects = assessed["contrasts"]
    for left,right in ("BA","DC","FE"):
        item = effects[f"post-{left} minus post-{right}"]
        assert item["matched"]==DESIGN["seeds"][:8]
        assert item["effects"]["start"]["mean"]==3
        assert item["effects"]["final"]["mean"]==8
        assert item["effects"]["delta"]["mean"]==5
        assert item["effects"]["first_delta"]["interval"]==[10,10]
    assert effects["post-D search minus direct"]["effects"]["delta"]["mean"]==2
    assert assessed["decisions"]["base-A"]["verdict"]=="pending"


def test_public_summary_shows_thresholds_and_no_early_interval():
    from go_study.contrasts import report

    blank = report(study({}))
    assert "Pending" in blank and "post-D minus post-C" in blank
    cases = {j.run_id:example(j) for j in jobs() if j.seed_index==1 and j.start=="post" and j.arm in "AB"}
    text = report(study(cases))
    assert "post-B | Direct | Tactical + UCT | 1 | 1 | 1 | 0 |" in text
    assert "post-B minus post-A" in text and str(DESIGN["seeds"][0]) in text
    assert "+10.00" in text and "+5.00" in text and "1 / 8" in text
    assert "0.00000" not in text
