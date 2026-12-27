"""Report illustrative actor and time scope independently from final strength."""
from go_study import az_first, az_report
from go_study.records import read_json
from go_study.verbal import NAME


def test_first_block_only(tmp_path):
    record = read_json(az_first.path(NAME))
    az_report.write(None,tmp_path,"Second block in progress",first=record)
    doc = (tmp_path/"experiment.md").read_text(encoding="utf-8")
    assert "First block" in doc and "1,161,911" in doc and "7,902" in doc
    assert "Second block in progress" in doc and "Final vs start" not in doc
    assert "starting player" in doc and "G3" in doc and "D2" in doc
    assert "First block" in (tmp_path/"learnings.md").read_text(encoding="utf-8")
    assert "training-" in az_first.brief(record)
    assert "training-" not in az_first.brief(record,complete=True)


def test_interim_data_excludes_microbatch_timestamps():
    data = az_first.surface(NAME,None)
    assert "microbatches" not in data and "losses" not in data
    assert "G3" in data["case"] and "280/284" in data["summary"]
    assert data["training"]["updates"]==4
