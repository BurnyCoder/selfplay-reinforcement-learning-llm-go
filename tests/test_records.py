"""Exercise the failure boundaries without a player or any published study record."""
import json

import pytest

from go_study.records import Journal, Snapshots, read_json, read_lines, write_json, write_lines


def test_record_roundtrip_and_logging(tmp_path, capsys):
    """JSON precision, ordering, rotation and full prompts survive a restart."""
    record = {"prompt": "X O .\n"*100, "scores": list(range(82)), "value": -0.75}
    dest = tmp_path / "blocks/01.jsonl.zst"
    write_lines(dest, [record, record])
    assert list(read_lines(dest)) == [record, record]
    with Journal("test", tmp_path, rotate=5) as log:
        log.emit("prediction", **record)
        log.emit("prediction", **record)
        log.emit("error", message="Scripted failure")
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events[0]["prompt"] == record["prompt"] and events[0]["scores"] == record["scores"]
    assert all(x["at"].endswith("Z") for x in events)
    files = sorted((tmp_path/"test").glob("*.jsonl.zst"))
    assert len(files) >= 2
    assert [r for f in files for r in read_lines(f)] == events
    assert read_json(tmp_path/"live.json")["error"]["message"] == "Scripted failure"
    assert not list(tmp_path.rglob("*.tmp"))
    with pytest.raises(ValueError):
        write_json(tmp_path/"bad.json", {"oops": float("nan")})


def test_restore_previous_and_refuse_mismatch(tmp_path):
    """A stopped write must not overwrite both recovery slots."""
    saves = Snapshots(tmp_path, "id-1")
    assert saves.restore() is None
    saves.save({"step": 1})
    saves.save({"step": 2})
    assert saves.restore()["step"] == 2
    with pytest.raises(ValueError):
        Snapshots(tmp_path, "id-2").restore()
    newest = saves.current()
    newest.write_bytes(b"unfinished")
    assert saves.restore()["step"] == 1
    saves.save({"step": 3})
    assert saves.restore()["step"] == 3
    for f in tmp_path.glob("*.pt"):
        f.write_bytes(b"broken")
    with pytest.raises(RuntimeError):
        saves.restore()
