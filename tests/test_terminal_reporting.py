"""Conditional training must never be reported as a primary result or a third readout."""
from dataclasses import asdict

import pytest
from test_digit_reporting import synthetic

from go_study import az_report, az_run, az_shared, match_overview
from go_study.az_model import specification
from go_study.public_player import repository
from go_study.records import read_json
from go_study.verbal import NAME, SOLVER, TERMINAL_RUN


def test_preview_is_not_a_model_result_and_has_stable_denominators(tmp_path,monkeypatch):
    data = read_json(az_shared.PROJECTED)
    assert data["training"] is False
    assert data["checks"]==len(data["examples"])==data["sample"]["draws"]
    assert data["distinct"]==len(set(data["examples"]))
    assert all(x.startswith(NAME+"/b01/") for x in data["examples"])
    text = az_shared.note(data)
    assert "CPU" in text and str(data["sample"]["changed"]) in text
    monkeypatch.setattr(az_shared,"preview",lambda path:data)
    assert az_run.dispatch("preview",tmp_path,terminal=True)["sample"]==data["sample"]
    with pytest.raises(ValueError):
        az_run.dispatch("preview",tmp_path)
    with pytest.raises(ValueError):
        az_run.dispatch("preview",tmp_path,digits=True,terminal=True)
    data["checks"] -= 1
    with pytest.raises(ValueError):
        az_shared.note(data)


def test_render_conditional_without_conflating_player_or_counting_an_extra_evaluation(tmp_path):
    run = TERMINAL_RUN
    assert repository(asdict(specification(run).job))==SOLVER["model"]
    row = synthetic(NAME)
    row["config"]["job"]["run_id"] = row["training"]["run_id"] = run
    row["terminal_replay"] = {"1":read_json(az_shared.PROJECTED)["sample"]}
    card = az_report.card(row,"c"*40)
    assert "--public --terminal" in card and "terminal-protocol.md" in card
    assert "shared" in card.lower() and "Win / draw / loss" in card
    assert "first block" in az_report.note(row).lower()
    az_report.write(row,tmp_path/run,run=run)
    doc = (tmp_path/run/"experiment.md").read_text(encoding="utf-8")
    assert "terminal-protocol" in doc and "affected" in doc.lower()
    assert "literal digit" not in doc
    result = match_overview.rows({"terminal":row})
    assert [r["updates"] for r in result if run in r["url"]]==[1]
    assert all(r["search"]=="Pending" for r in result)
