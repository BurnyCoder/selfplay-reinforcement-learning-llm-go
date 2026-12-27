"""Exercise the public search record without using prompts or games from the worker."""
import pytest
from test_az_trace import Capture, Words

from go_study import az_depth, az_trace
from go_study.az_model import specification
from go_study.az_report import names
from go_study.records import read_json, read_lines, write_lines
from go_study.rollout import new_games, play_batch
from go_study.verbal import NAME


def test_replay_publicly_without_private_logs(tmp_path,monkeypatch):
    s = specification()
    monkeypatch.setattr(az_trace,"LOGS",tmp_path/"local")
    monkeypatch.setattr(az_depth,"PREFIX",tmp_path/"none")
    actor = Capture(Words())
    for i in [1,2]:
        games = new_games(s,i,0)
        play_batch(games,s,i,actor.predict,actor,lambda _:None)
        write_lines(tmp_path/"blocks"/f"{i:02d}.jsonl.zst",games)
    folder = az_trace.LOGS/NAME
    write_lines(folder/"rows.jsonl.zst",actor.rows)
    expected = az_trace.audit_search(tmp_path,s,actor.codec,rebuild=True)
    (folder/"rows.jsonl.zst").unlink()
    record = {"tree_replay":expected}
    assert az_trace.TRAIN in names(record) and az_trace.MATCH not in names(record)
    assert "Block 2" in az_depth.report(record)
    assert az_trace.audit_search(tmp_path,s,actor.codec)==expected
    path = tmp_path/az_trace.TRAIN
    rows = list(read_lines(path))
    write_lines(path,rows[:-1])
    with pytest.raises(ValueError):
        az_trace.audit_search(tmp_path,s,actor.codec)


def test_published_prefix_requires_unaltered_counts():
    raw = read_json(az_depth.PREFIX)
    assert f"{raw['saved']['decisions']} moves" in az_depth.prefix_note(raw)
    raw["prefix"][0]["stats"]["visit_tie"] += 1
    with pytest.raises(ValueError):
        az_depth.prefix_note(raw)
