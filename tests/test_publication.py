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


def test_allowlist_no_secret_or_state():
    for path in [".env",".env.local","logs/status.json","private/optimizer.pt",
                 "results/local/secret.json","src/.env","docs/../.env","docs/secret.pem",
                 "docs/private.txt","docs/code.py",".git/config","tests/recovery.pt"]:
        assert not allowed(path)
    for path in ["src/go_study/cli.py","docs/index.html","README.md","reports/paper.pdf",
                 "results/study.json","protocol/study.toml","tests/test_workflow.py"]:
        assert allowed(path)
