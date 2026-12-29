"""Verify that the CPU report setup does not fetch models, engines or arbitrary revisions."""
from pathlib import Path

import huggingface_hub
import pytest

from go_study import cli, encoding, language_probe


def test_tokenizer_download_is_pinned_and_excludes_weights(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(encoding, "CACHE", tmp_path)

    def snapshot(repo_id, *, revision, cache_dir, allow_patterns):
        assert Path(cache_dir) == tmp_path
        assert set(allow_patterns) == {"config.json", "tokenizer.json", "tokenizer_config.json",
                                       "chat_template.jinja", "merges.txt", "vocab.json"}
        start = encoding.DESIGN["order"][len(seen)]
        cfg = encoding.DESIGN[start]
        assert (repo_id, revision) == (cfg["id"], cfg["revision"])
        seen.append(start)
        return encoding.snapshot(start)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    cli.main(["fetch", "--tokenizers-only"])
    assert seen == encoding.DESIGN["order"]


def test_missing_tokenizer_points_to_setup(monkeypatch, tmp_path):
    monkeypatch.setattr(language_probe, "snapshot", lambda _: tmp_path)
    with pytest.raises(FileNotFoundError, match="fetch --tokenizers-only"):
        language_probe.chat_tokenizer()
