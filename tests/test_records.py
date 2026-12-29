"""Exercise the failure boundaries without a player or any published study record."""
import json

import pytest

from go_study.records import Journal, Snapshots, read_json, read_lines, write_json, write_lines


def test_cpu_only_logging_never_probes_gpu(monkeypatch):
    """NVML is independent of CUDA device selection. Do not initialize it in CPU runs."""
    import sys
    from types import SimpleNamespace

    from go_study.records import Meter

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setitem(sys.modules, "pynvml", SimpleNamespace(nvmlInit=lambda: pytest.fail("GPU probe")))
    assert Meter().nvml is None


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


def test_writer_error_preserved_if_cleanup_locked(tmp_path, monkeypatch):
    """Report the original I/O failure even if Windows holds the failed temporary file open."""
    from pathlib import Path

    import torch

    saves = Snapshots(tmp_path, "planned")
    saves.save({"step": 48})
    handles = []

    def interrupted(payload, stream):
        handles.append(stream)
        stream.write(b"partial")
        raise OSError("checkpoint write failed")

    def locked(*args, **kwargs):
        raise PermissionError("locked during cleanup")

    with monkeypatch.context() as m:
        m.setattr(torch, "save", interrupted)
        m.setattr(Path, "unlink", locked)
        with pytest.raises(OSError, match="checkpoint write failed") as info:
            saves.save({"step": 96})
    assert handles[0].closed
    assert "locked during cleanup" in str(info.value.__notes__)
    assert Snapshots(tmp_path, "planned").restore() == {"step": 48}


@pytest.mark.parametrize("damage", ["empty", "truncated", "crc"])
def test_silent_damage_cannot_replace_the_committed_slots(tmp_path, monkeypatch, damage):
    """Reopening the ZIP must also catch a damaged tensor with a valid central directory."""
    import io

    import torch

    saves = Snapshots(tmp_path, "planned")
    saves.save({"step": 0})
    saves.save({"step": 48})
    original = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    data = io.BytesIO()
    torch.save({"step": 96, "tensor": torch.arange(64, dtype=torch.uint8)}, data)
    blob = data.getvalue()
    assert blob.count(bytes(range(64))) == 1

    def corrupt(payload, stream):
        if damage == "crc":
            stream.write(blob.replace(bytes(range(64)), bytes(64)))
        elif damage == "truncated":
            stream.write(blob[:200])

    monkeypatch.setattr(torch, "save", corrupt)
    with pytest.raises(OSError, match="checkpoint archive"):
        saves.save({"step": 96})
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == original
    assert Snapshots(tmp_path, "planned").restore() == {"step": 48}
