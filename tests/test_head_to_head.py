"""Check the supplementary comparison independently of the registered match denominator."""
from dataclasses import replace

import numpy as np
import pytest

from go_study.head_to_head import ARCHIVE, NAME, audit, batches, play_matches, summarize
from go_study.openings import bank, family
from go_study.records import read_lines
from go_study.scripted import Quiet, Scripted
from go_study.training import Spec, Workspace
from go_study.value_check import PILOT


def test_fresh_matched_openings():
    from go_study.go import replay

    plan = batches(9)
    assert [(m,len(games),games[0]["color"]) for m,games in plan]==[
        ("puct",16,1),("puct",16,-1),("direct",16,1),("direct",16,-1)]
    test,dev = bank(9)
    expected = [list(dev[i+j]) for i in (0,16,32,48) for j in range(1,5)]
    families = {family(replay(9,h)) for h in expected}
    assert len(families)==16
    assert families.isdisjoint(family(replay(9,h)) for h in (*test,*dev[::16]))
    for _,games in plan:
        assert [g["opening"] for g in games]==expected
    assert plan[0][1]==plan[2][1] and plan[1][1]==plan[3][1]


class Pass:
    def predict(self,states):
        """One synthetic player always passes to make swapped role errors visible."""
        logits = np.zeros((len(states),states[0].pass_move+1))
        logits[:,-1] = 100
        return logits,np.zeros(len(states))


def test_both_budgets_are_audited_and_resume_cannot_reassign_players(tmp_path):
    spec = Spec(replace(PILOT,run_id=NAME),7,64,trials=2)
    space = Workspace(tmp_path,tmp_path/"work")
    hashes = {"start":"a"*64,"final":"b"*64}
    play_matches(spec,space,Quiet(),Pass(),Scripted(),hashes)
    rows = list(read_lines(space.raw/ARCHIVE))
    result = audit(spec,rows)
    assert len(rows)==len(result)==64
    from go_study.duel_report import compact, figure, note, write

    test = {"source":PILOT.run_id,"id":NAME,"weights":hashes,"size":7,"trials":2,
            "games":result,"overlap":{"families":[],"remaining":16},"resources":{"elapsed_s":12},
            "scores":summarize(result,[]),"sensitivity":summarize(result,[])}
    data = compact(test,spec,hashes)
    assert len(data["games"][0]["board"])==7 and "32" in note(data)
    image = figure(data)
    assert image.width==1440 and image.height>450
    write(data,tmp_path/"output")
    text = (tmp_path/"output/experiment.md").read_text(encoding="utf-8")
    assert "Direct" in text and "Passes after the opening" in text
    # The initial checkpoint always passes. Color swaps must not transfer its moves to its opponent.
    from go_study.duel_report import pass_counts

    counts = pass_counts(data)
    for mode in ("puct","direct"):
        for color in (1,-1):
            passes,turns = counts[mode,"initial",color]
            assert passes==turns and turns>0
    with pytest.raises(ValueError):
        compact(dict(test,games=result[::-1]),spec,hashes)
    with pytest.raises(ValueError):
        compact(dict(test,scores={}),spec,hashes)
    with pytest.raises(ValueError):
        compact(test,spec,dict(hashes,final="unverified"))
    for i,g in enumerate(rows):
        assert g["mode"]==("puct" if i<32 else "direct")
        assert g["points"]==(1+g["color"]*g["winner"])/2
        for d,m in zip(g["decisions"],g["moves"][len(g["opening"]):],strict=True):
            assert sum(d["visits"])==(2 if i<32 else 0)
            if d["role"]=="start":
                assert m==49
    # A complete cursor accepts only identical inputs and never calls either actor twice.
    play_matches(spec,space,Quiet(),None,None,hashes)
    assert rows==list(read_lines(space.raw/ARCHIVE))
    with pytest.raises(ValueError):
        play_matches(spec,space,Quiet(),None,None,dict(hashes,start=hashes["final"]))
    with pytest.raises(ValueError):
        audit(spec,rows[:-1])
    with pytest.raises(ValueError):
        audit(spec,[rows[1],rows[0],*rows[2:]])
    decision = next(d for d in rows[0]["decisions"] if d["role"]=="start")
    decision["visits"] = [0]*50
    with pytest.raises(ValueError):
        audit(spec,rows)


def test_search_loss_headline_is_derived_and_requires_a_clean_sweep():
    """A draw must prevent an all-loss claim, even with no wins."""
    from go_study.duel_report import note

    games = [{"opening_id":o,"mode":mode,"color":c,"points":0}
             for mode in ("puct","direct") for c in (1,-1) for o in range(3)]
    phrase = "With search on both sides, trained Qwen lost all 6 games to its starting checkpoint."
    assert phrase in note({"scores":summarize(games,[])})
    games[0]["points"] = .5
    assert phrase not in note({"scores":summarize(games,[])})


def test_post_opening_passes_use_actual_turn_and_checkpoint():
    """Treat the opening as fixed. Count every later move, including the two final passes."""
    from go_study.duel_report import pass_counts

    data = {"size":7,"openings":[[1,2]],"games":[
        {"mode":"direct","opening_id":0,"color":-1,"moves":[1,2,49,3,4,49,49]},
        {"mode":"puct","opening_id":0,"color":1,"moves":[1,2,5,49,49]}]}
    assert pass_counts(data)=={("direct","trained",-1):(1,2),("direct","initial",1):(2,3),
                               ("puct","trained",1):(1,2),("puct","initial",-1):(1,1)}


def test_points_scored_from_final_weights_and_families_filtered_as_pairs():
    rows = [{"mode":m,"color":side,"opening_id":i,"points":p}
            for m in ("puct","direct") for side in (1,-1)
            for i,p in enumerate((1 if side==1 else 0,.5))]
    original = summarize(rows,[])
    for mode in ("puct","direct"):
        v = original[mode]
        assert [v[k] for k in ("wins","draws","losses","black","white","score")]==[1,2,1,1.5,.5,50]
        assert summarize(rows,[0])[mode]["draws"]==2
        assert summarize(rows,[0,1])[mode]["score"] is None
    with pytest.raises(ValueError):
        summarize(rows[:-1],[])
