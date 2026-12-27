"""Exercise both language releases and the complete printed pages on synthetic records."""
import pymupdf
import pytest
from PIL import Image
from test_digit_reporting import synthetic

from go_study import az_plots, az_report
from go_study.az_match import plan, summary
from go_study.paper import Paper
from go_study.verbal import DIGIT_RUN, NAME


def release(run,repeat):
    """Use known fractions and a degenerate bootstrap to catch clipped endpoint intervals."""
    sample = synthetic(run)
    block = sample["observed"]["blocks"][0]
    sample["observed"]["blocks"] = [dict(block,block=i,mean_reward=z,examples=64,
                                        distinct_examples=45,longest=200,visits=1024)
                                      for i,z in enumerate([-.5,.75],1)]
    sample["training"].update(metrics=[{"block":i,"step":i,"value_mse":.5/i,"policy":2/i} for i in [1,2]],
                              updates=2,examples=128)
    x = sample["observed"]["examples"]["1"]
    x.update(board=["O........"]+["........."]*8,turn=1,tokens=[1]*12000+[2],
             reason="A long answer. "*4000,move=40,visits=[0]*40+[16]+[0]*41,policy=[0.]*40+[1.]+[0.]*41)
    x["favorite"] = x["action"]
    sample["observed"]["examples"]["-1"] = dict(x,reward=-1,ply=5,turn=-1)
    panels = {}
    for key in ("primary","repeat","uniform-start","uniform-final"):
        if key=="repeat" and not repeat:
            continue
        label = "uniform" if key.startswith("uniform-") else key
        games = [dict(g,points=int(repeat) if key=="primary" else .5)
                 for side in plan(label,run) for g in side]
        players = (key.split("-")[1],"uniform") if key.startswith("uniform-") else ("final","start")
        panels[key] = {"scores":summary(games,[]),"sensitivity":summary(games,[]),
                       "choices":{a:{"player":27,"passes":3,"uniform_on_player":1.1} for a in players}}
    effect = {"positions":8,"changed_text":6,"changed_tokens":6,"changed_top":1,"mean_tv":.057,"mean_absolute_value_change":.14}
    sample["evaluation"] = {"panels":panels,"difference":{"change":0.,"interval":[0.,0.]},
                            "reason_effect":{"start":effect,"final":effect}}
    return sample


@pytest.mark.parametrize("run,repeat",[(NAME,True),(DIGIT_RUN,False)])
def test_complete_training_and_match_figures_in_manuscript(tmp_path,run,repeat):
    r = release(run,repeat)
    curves = az_plots.training(r)
    assert [b["mean_reward"] for b in curves["blocks"]]==[-.5,.75]
    assert curves["games"]==2 and curves["updates"]==2
    assert [b["mean_visited"] for b in curves["blocks"]]==[3.,3.]
    assert len(az_plots.images(r))==3
    az_plots.save(r,tmp_path)
    for name in az_plots.images(r):
        assert name in az_report.brief(r)
        with Image.open(tmp_path/name) as image:
            assert image.width==1440 and image.height>400
    p = Paper(tmp_path/"test.pdf","27 December 2026")
    az_plots.pages(p,r,tmp_path)
    p.finish()
    with pymupdf.open(tmp_path/"test.pdf") as doc:
        assert len(doc)==3
        assert "second pass" in doc[-1].get_text().lower() and "total variation" in doc[-1].get_text().lower()
        text = " ".join(page.get_text() for page in doc)
        assert "Self-play" in text and "95%" in text
        assert run in {a["uri"].split("/")[-2] for page in doc for a in page.get_links() if "uri" in a}
        assert ("Reserved openings" in text)==repeat
    del r["evaluation"]
    assert len(az_plots.images(r))==2
    r["training"]["metrics"][1]["step"] = 1
    with pytest.raises(ValueError):
        az_plots.training(r)


def test_no_occupied_board_keeps_curves_without_inventing_examples():
    r = release(NAME,False)
    r["observed"]["examples"] = {}
    del r["evaluation"]
    assert len(az_plots.images(r))==1
    assert "No occupied" in az_report.brief(r)
