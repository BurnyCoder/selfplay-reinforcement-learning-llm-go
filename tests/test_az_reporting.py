"""A language player must never inherit an earlier score, prompt or run count."""
import pytest

from go_study import az_report
from go_study.registry import digest
from go_study.verbal import NAME


def test_language_report_stages_and_exact_outputs():
    assert "pending" in az_report.note(None).lower()
    row = {"training":{"updates":12},"observed":{"blocks":[{"games":7,"positions":768}],"examples":{
        "1":{"prompt":"Board with occupied point","reason":" I defend.","token":" ee","action":"E5",
             "reward":1,"stop":"period","favorite":"A9","game":"x","ply":4,"wdl":[.2,.3,.5],
             "value":-.3,"visits":[0,16],"move":1,"policy":[.7,.3]}}}}
    assert "12" in az_report.note(row) and "pending" in az_report.note(row).lower()
    card = az_report.card(row,"a"*40)
    for x in (" I defend.","Board with occupied point"," ee","E5",NAME,"Qwen/Qwen3.5-0.8B"):
        assert x in card
    panels = {k:{"scores":{"games":32,"wins":16,"draws":16,"losses":0}} for k in ("primary","uniform-start","uniform-final")}
    row["evaluation"] = {"panels":panels}
    assert "no majority" in az_report.note(row).lower()
    panels["primary"]["scores"].update(wins=17,draws=15)
    with pytest.raises(ValueError):
        az_report.note(row)


def test_language_release_rejects_noncanonical_file_or_changed_bytes(tmp_path):
    record = {"files":{}}
    for name in az_report.names(record):
        path = tmp_path/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text("test")
        record["files"][name] = digest(path)
    files = az_report.files(record,tmp_path)
    assert files["runs/"+NAME+"/model.json"]==tmp_path/"model.json"
    record["files"]["private.json"] = "d"*64
    with pytest.raises(ValueError):
        az_report.files(record,tmp_path)
    del record["files"]["private.json"]
    (tmp_path/"model.json").write_text("different")
    with pytest.raises(ValueError):
        az_report.files(record,tmp_path)
