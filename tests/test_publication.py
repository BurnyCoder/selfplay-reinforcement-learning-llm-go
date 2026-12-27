"""Exercise upload interruption, exact object verification and allowlist exclusions offline."""
from types import SimpleNamespace

import pytest

from go_study.publication import allowed, blob_id, project_files, sensitive, transfer


def test_manifest_checks_data_without_matching_detector_source():
    assert sensitive("-"*5+"BEGIN PRIVATE KEY"+"-"*5)
    assert sensitive("hf_"+"A"*32)
    assert not sensitive("PRIVATE KEY"+"-"*5)
    assert "project/reports/paper.pdf" in project_files()


class MockHub:
    """Persist the prefix written before an interrupted transfer. No real network I/O."""

    def __init__(self):
        self.files = {}
        self.first = True
        self.sent = []

    def repo_info(self,*args,**kwargs):
        return SimpleNamespace(sha="mock",private=False)

    def get_paths_info(self,repo_id,paths,**kwargs):
        return [SimpleNamespace(path=k,size=len(self.files[k]),lfs=None,blob_id=blob_id(self.files[k]))
                for k in paths if k in self.files]

    def create_commit(self,repo_id,operations,**kwargs):
        for op in operations:
            self.files[op.path_in_repo] = op.path_or_fileobj
            self.sent.append(op.path_in_repo)
            if self.first:
                self.first = False
                raise InterruptedError


def test_recover_partial_upload_without_duplicates():
    mock = MockHub()
    contents = {"README.md":b"overview","results/data.json":b"{}"}
    with pytest.raises(InterruptedError):
        transfer(mock,mock,"demo","dataset",contents,"test")
    assert transfer(mock,mock,"demo","dataset",contents,"test")=="mock"
    assert mock.files==contents and mock.sent==list(contents)
    mock.files["README.md"] = b"bad data"
    transfer(mock,mock,"demo","dataset",contents,"test")
    assert mock.files==contents and len(mock.sent)==3


def test_publish_only_the_trace_bound_to_this_run(monkeypatch,tmp_path):
    """The presence of local files alone must never extend the published file list."""
    from go_study import publication
    from go_study.opening_search import FILENAME
    from go_study.records import write_json
    from go_study.registry import digest

    monkeypatch.setattr(publication,"RESULTS",tmp_path)
    monkeypatch.setattr(publication,"LOCAL",tmp_path)
    folder = tmp_path/"pilot"
    folder.mkdir()
    updates = folder/"updates.jsonl.zst"
    updates.write_bytes(b"losses")
    trace = folder/FILENAME
    trace.write_bytes(b"opening")
    write_json(tmp_path/"runs/pilot.json",{"training":{"blocks":[]},
               "audit":{"replay":{"sha256":digest(updates)}}})
    path = f"runs/pilot/{FILENAME}"
    assert path not in publication.raw_files("pilot")
    summary = {"run_id":"other","early":{"sha256":digest(trace)}}
    file = tmp_path/"search/pilot.json"
    write_json(file,summary)
    with pytest.raises(ValueError,match="trace"):
        publication.raw_files("pilot")
    summary["run_id"] = "pilot"
    write_json(file,summary)
    assert publication.raw_files("pilot")[path]==trace
    trace.write_bytes(b"unexpected")
    with pytest.raises(ValueError,match="trace"):
        publication.raw_files("pilot")


def test_partial_pilot_files_follow_only_the_public_block_digests(tmp_path,monkeypatch):
    """No file from a later in-flight game, backup or unrelated path can enter the upload."""
    from go_study import publication
    from go_study.registry import digest
    from go_study.value_check import PILOT

    monkeypatch.setattr(publication,"LOCAL",tmp_path)
    folder = tmp_path/PILOT.run_id
    (folder/"blocks").mkdir(parents=True)
    names = ["config.json","blocks/01.jsonl.zst","blocks/01.selection.json","timing-01.json"]
    for path in [*names,"blocks/02.jsonl.zst","timing-02.json","optimizer.pt",".env"]:
        (folder/path).write_bytes(b"fixture")
    d = {"run_id":PILOT.run_id,"blocks":[{"block":1,"sha256":digest(folder/names[1])}],
         "metadata":{p:digest(folder/p) for p in names if p!=names[1]}}
    assert set(publication.pilot_files(d))=={f"runs/{PILOT.run_id}/{name}" for name in names}
    with pytest.raises(ValueError):
        publication.pilot_files(dict(d,run_id="other"))
    with pytest.raises(ValueError):
        publication.pilot_files(dict(d,metadata={**d["metadata"],".env":digest(folder/".env")}))
    for name in names:
        (folder/name).write_bytes(b"changed")
        with pytest.raises(ValueError,match="digest"):
            publication.pilot_files(d)
        (folder/name).write_bytes(b"fixture")


def test_actor_trace_is_tied_to_the_verified_prefix(tmp_path,monkeypatch):
    """The public trace is a single verified derivative of the same games as the outcome report."""
    from go_study import publication
    from go_study.actor_batches import PILOT, PREFIX, TRACE
    from go_study.registry import digest

    monkeypatch.setattr(publication,"LOCAL",tmp_path)
    trace = tmp_path/PILOT.run_id/TRACE
    trace.parent.mkdir()
    trace.write_bytes(b"fixture")
    blocks = [{"block":i,"sha256":str(i),"inputs":3,"calls":1} for i in range(1,PREFIX+1)]
    d = {"run_id":PILOT.run_id,"sha256":digest(trace),"blocks":blocks,
         "timing":[{"n":3,"count":1,"median_ms":10}]}
    data = {"batches":d,"values":{"run_id":PILOT.run_id,"blocks":[dict(b) for b in blocks]}}
    assert publication.batch_files(data)=={f"runs/{PILOT.run_id}/{TRACE}":trace}
    for change in ({"sha256":"changed"},{"run_id":"wrong"},{"blocks":blocks[:-1]},
                   {"blocks":[dict(blocks[0],disjoint=2),*blocks[1:]]}):
        with pytest.raises(ValueError):
            publication.batch_files(data|{"batches":d|change})
    data["values"]["blocks"][0]["sha256"] = "changed"
    with pytest.raises(ValueError):
        publication.batch_files(data)


def test_allowlist_no_secret_or_state():
    for path in [".env",".env.local","logs/status.json","private/optimizer.pt",
                 "results/local/secret.json","src/.env","docs/../.env","docs/secret.pem",
                 "docs/private.txt","docs/code.py",".git/config","tests/recovery.pt"]:
        assert not allowed(path)
    for path in ["src/go_study/cli.py","docs/index.html","README.md","reports/paper.pdf",
                 "results/study.json","protocol/study.toml","tests/test_workflow.py"]:
        assert allowed(path)
