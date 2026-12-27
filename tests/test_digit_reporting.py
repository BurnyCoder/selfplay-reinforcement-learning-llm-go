"""Synthetic training releases exercise the report code without creating any work products."""
import numpy as np
import pytest

from go_study import az_report, publication
from go_study.az_diagnostics import ROOT_MEANS
from go_study.records import write_json
from go_study.registry import digest
from go_study.verbal import DIGIT_RUN, NAME, settings


def synthetic(run):
    """Use the archive's nested error dictionaries and retain per-block supervision."""
    output = {"wdl":[.1,.2,.7]} if run==NAME else {"digits":"5"*82+"0","digit_tokens":[20]*82+[15]}
    x = {"prompt":"Board and turn","reason":" A line.\nNext line. ","token":" ee","action":"E5","reward":1,
         "stop":"eos","favorite":"A9","game":"x","ply":4,"value":-.6 if run==NAME else -1,
         "visits":[0,16],"move":1,"policy":[.7,.3],**output}
    block = {"block":1,"games":1,"positions":64,"black":1,"draw":0,"white":0,"passes":2,"empty":0,
             "pass_probability":.05,"distinct":3.0,"distinct_reasons":64,"mean_length":7.0,
             **dict.fromkeys(ROOT_MEANS,0.)}
    if run==DIGIT_RUN:
        block["ratings"] = {"distinct":1.0,"constant":1.0,"values":[64]+[0]*8,"visit_ties":.5,
                            "rating_ties":1.0,"action_distance":.6,"value_distance":.3}
    return {"config":{"job":{"run_id":run}},"training":{"run_id":run,"updates":1,"seconds":50,
            "resources":{},"metrics":[{"policy":1.2,"value_mse":.7,"block":1}]},
            "observed":{"blocks":[block],"examples":{"1":x}},
            "audit":{"replay":{"examples":64,"steps":1,"maximum_error":{"loss":1.2e-6,"policy":3e-7,"value_mse":2e-7}}}}


@pytest.mark.parametrize("run",[DIGIT_RUN,NAME])
def test_report_uses_same_release_and_real_replay_shape(tmp_path,run):
    row = synthetic(run)
    az_report.write(row,tmp_path/run,run=run)
    doc = (tmp_path/run/"experiment.md").read_text(encoding="utf-8")
    card = az_report.card(row,"c"*40)
    brief = az_report.brief(row)
    public = "go-study az verify --public"+(" --digits" if run==DIGIT_RUN else "")
    assert public+"`" in card and "No Qwen weights" in card
    for surface in (card,brief,doc):
        assert run in surface and " A line.\nNext line." in surface
        if run==DIGIT_RUN:
            assert "5"*82 in surface and "draw / loss" not in surface and NAME not in surface
        else:
            assert "Win / draw / loss" in surface and DIGIT_RUN not in surface
    assert "1.2e-06" in doc and settings(run)["model"] in doc
    if run==DIGIT_RUN:
        assert "50.0%" in doc and "64 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0" in doc
        assert "language-pause" not in doc and "language-schedule" not in doc


def test_digit_publication_uses_unique_raw_directory(tmp_path,monkeypatch):
    folder = tmp_path/"local"/DIGIT_RUN
    row = synthetic(DIGIT_RUN)
    row["files"] = {}
    for file in az_report.names(row):
        path = folder/file
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(np.uint8(0).tobytes())
        row["files"][file] = digest(path)
    monkeypatch.setattr(az_report,"RESULTS",tmp_path)
    monkeypatch.setattr(publication,"LOCAL",tmp_path/"local")
    write_json(az_report.result_path(DIGIT_RUN),row)
    result = publication.raw_files(DIGIT_RUN)
    assert set(result)=={"runs/"+DIGIT_RUN+"/"+file for file in row["files"]}
    assert publication.published_record({"az":1,"numbers":2},DIGIT_RUN)==2
    assert publication.published_record({"az":1,"numbers":2},NAME)==1
