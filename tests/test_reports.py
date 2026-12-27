"""Check the evidence boundary before publishing diagrams, tables or progress claims."""
import json

import pytest

from go_study.records import read_json
from go_study.registry import RESULTS
from go_study.reports import collect, replace_section


def test_pending_release_has_no_invented_scores():
    data = collect([])
    assert data["counts"]["jobs"]==180 and data["counts"]["evaluated"]==0
    assert data["assessment"]["decisions"]["base-A"]["p"] is None
    assert data["batch_size"]==64
    assert data["runs"]==[] and data["example"]["kind"]=="scripted"
    from go_study.publication import dataset_card
    from go_study.reports import study_text

    data.update(snapshot="Dated snapshot",projection="Conditional cost")
    card = dataset_card(data,"revision").decode()
    assert study_text(data) in card
    assert "beat its own starting checkpoint" in card and "equal search" in card
    assert "Dated snapshot" in card and "Conditional cost" in card
    assert "az verify --public" in card and "evaluation-search.jsonl.zst" in card
    assert "Language matches use search on both sides" in card
    assert sum(r["jobs"] for r in data["arms"])==180
    assert data["example"]["states"][0]["board"][0]=="........."
    with pytest.raises(ValueError):
        collect([read_json(RESULTS/"rehearsal.json")])
    json.dumps(data,allow_nan=False)


def test_partial_pilot_does_not_count_as_a_trained_model():
    from go_study.value_report import pending

    d = read_json(RESULTS/"checks"/"pilot-values.json")
    text,lessons = pending(d)
    assert d["run_id"] in text and "pending" in text
    assert "values.md" in lessons
    assert "self-play" in text and "study" in text


def test_replace_limited_to_markers():
    text = "keep\n<!-- begin counts -->\nold\n<!-- end counts -->\ntoo"
    new = replace_section(text,"counts","new")
    assert new==text.replace("old","new")
    assert replace_section(new,"counts","new")==new
    with pytest.raises(ValueError):
        replace_section(new,"missing","test")
