"""Fixed prompt, legality and order tests before the first held-out language match."""
from copy import deepcopy
from math import log

import pytest

from go_study.az_compare import comparison, openings, pass_counts, predictions
from go_study.records import write_lines


def row(p,value,*,label="same",legal=(0,1,81)):
    a = [0.]*82
    a[-1] = log((len(legal)-1)*p/(1-p))
    return {"prompt":label,"legal":list(legal),"logits":a,"value":value,"uses":1}


def test_only_exact_inputs_match_and_duplicates_cannot_change_the_weight():
    groups = [
        {"key":["1","x",1],"answers":[dict(row(.75,1.),uses=400),row(.4,-1,label="different")]},
        {"key":["1","x",2],"answers":[row(.1,-.5),row(.2,-.25,legal=(0,81))]},
        {"key":["2","x",1],"answers":[row(.25,.5),row(.5,.2,legal=(1,81))]}]
    out = predictions(groups)
    assert out["count"]==1 and out["distinct"]==[3,2]
    assert out["pass_rate"]==pytest.approx([.75,.25]) and out["value"]==[1.,.5]
    assert out["decreased"]==1 and out["increased"]==0 and out["changed"]==[1,0]
    assert out["overlap_changed"]==1 and out["range"]==pytest.approx([-.5,.15])
    assert out["max_pass"]==pytest.approx(.65) and out["max_value"]==1.5
    with pytest.raises(ValueError):
        predictions([{"key":["3"],"answers":[row(.5,.1)]}])
    with pytest.raises(ValueError):
        predictions([{"key":["1"],"answers":[row(.5,.1,legal=(0,1))]}])


def test_higher_pass_probability_counts_as_an_increase_at_equal_value():
    a,b = row(.25,0),row(.5,0)
    out = predictions([{"key":["1"],"answers":[a]},{"key":["2"],"answers":[b]}])
    assert out["increased"]==1 and out["decreased"]==0
    assert out["range"]==pytest.approx([.25,.25])
    # Opening and search roots may both access the same input but the weight is one.
    assert "1 shared" in comparison(out)


def test_openings_use_first_black_turn_for_each_checkpoint(tmp_path):
    games = []
    for side in (-1,1):
        for i in range(2):
            pred = row(.8 if side==-1 else .2,.7,label=str(i))
            d = {"role":"player" if side==1 else "start","text":pred,"value":.7,"legal":pred["legal"]}
            games.append({"opening_id":i,"opening":[i,2],"color":side,"moves":[i,2,81],"decisions":[d]})
    dest = tmp_path/"primary.jsonl.zst"
    write_lines(dest,games)
    out = openings(dest)
    assert out["count"]==2 and out["pass_rate"]==pytest.approx([.8,.2])
    wrong = deepcopy(games)
    wrong[-1]["opening"] = [4,5]
    write_lines(dest,wrong)
    with pytest.raises(ValueError):
        openings(dest)
    games[-1]["decisions"][0]["text"]["prompt"] = "other"
    write_lines(dest,games)
    with pytest.raises(ValueError):
        openings(dest)


def test_known_loss_can_lead_visits_but_not_be_sampled():
    # Black trails by komi after White's pass. A second pass now would lose.
    moves = [0,1,2,81,3,81,81]
    p = [0.]*81+[1.]
    n = [0,0,0,1]+[0]*77+[3]
    game = {"moves":moves,"size":9,"decisions":[{"policy":p,"visits":n} for _ in moves]}
    out = pass_counts([game])
    assert out["lose"]==2 and out["lead"]==2 and out["played"]==1
    assert out["win"]==0 and out["won"]==0

def test_matching_plots_and_shared_counts_reach_the_public_outputs(tmp_path):
    import pymupdf
    from test_az_plots import release

    from go_study import az_plots, az_report
    from go_study.paper import Paper
    from go_study.verbal import NAME

    sample = release(NAME,True)
    p = predictions([{"key":["1"],"answers":[row(.1,-1.),row(.9,1.,label="also")]},
                     {"key":["2"],"answers":[row(.8,.3),row(.1,.5,label="also")]}])
    assert len(p["points"])==p["count"]==2
    stage = {"shared":p,"passes":[pass_counts([]),pass_counts([])]}
    sample.update(selfplay_comparison=stage,opening_comparison={"primary":p,"repeat":p})
    az_plots.save(sample,tmp_path)
    assert (tmp_path/f"shared-{NAME}.png").exists()
    paper = Paper(tmp_path/"analysis.pdf","27 December 2026")
    az_plots.pages(paper,sample,tmp_path)
    paper.finish()
    with pymupdf.open(tmp_path/"analysis.pdf") as doc:
        assert len(doc)==4 and "shared inputs" in " ".join(page.get_text() for page in doc)
    for result in (az_report.brief(sample),az_report.card(sample,"a"*40)):
        assert "2 shared inputs" in result and "first block" in result.lower()
        assert "primary openings" in result.lower() and "reserve openings" in result.lower()
