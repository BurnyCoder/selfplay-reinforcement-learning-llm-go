"""Exercise the public inference boundary entirely offline with synthetic export bytes."""
from dataclasses import asdict

import pytest

from go_study.calibration import development
from go_study.public_player import board, checkpoint, compare_probe, repository
from go_study.registry import DESIGN, digest, jobs


def test_public_repository_and_role():
    dev = asdict(development("post","A",0,"timing9"))
    assert repository(dev)==DESIGN["hub"]+"-dev-post-a"
    assert repository(asdict(jobs()[0]))==DESIGN["hub"]+"-study-post-a"
    with pytest.raises(ValueError):
        repository({**dev,"arm":"../../foreign"})


def test_require_known_hub_file_and_record_hash(tmp_path):
    job = asdict(development("post","A",0,"timing9"))
    file = tmp_path/"final.safetensors"
    file.write_bytes(b"fixture")
    record = {"config":{"job":job},"reload":{"exports":{"final":digest(file)}}}
    calls = []
    def fetch(**kw):
        calls.append(kw)
        return str(file)
    assert checkpoint(record,"final",fetch)==file
    assert calls[0]["filename"]==job["run_id"]+"/final.safetensors"
    assert calls[0]["token"] is False
    file.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        checkpoint(record,"final",fetch)
    with pytest.raises(ValueError):
        checkpoint(record,"first",fetch)
    assert len(calls)==2


def test_replay_history_and_reject_terminal_or_occupied_moves():
    assert board(9,["D4","E4","pass"]).moves==(30,31,81)
    for moves in (["I1"],["A1","A1"],["pass","pass"]):
        with pytest.raises(ValueError):
            board(9,moves)


def test_public_probe_checks_every_visit_even_when_top_move_matches():
    saved = {"prompts":["fixture"],"logits":[[.4,.5]],"values":[.2],
             "search_moves":[1],"visits":[[3,13]]}
    compare_probe(saved,saved)
    with pytest.raises(ValueError):
        compare_probe(saved,{**saved,"visits":[[4,12]]})
    with pytest.raises(ValueError):
        compare_probe(saved,{**saved,"values":[.3]})


def test_isolated_fit_weights_cannot_change_a_pilot_or_study_export(tmp_path,monkeypatch):
    """Only explicit diagnostic requests against the designated pilot may load these weights."""
    from go_study import fit_check
    from go_study.records import write_json

    job = asdict(development("post","A",1,"pilot"))
    record = {"config":{"job":job},"reload":{"exports":{"start":"initial","final":"trained"}}}
    fixed = tmp_path/"fixed.safetensors"
    fixed.write_bytes(b"diagnostic")
    file = tmp_path/"diagnostic.json"
    monkeypatch.setattr(fit_check,"RESULT",file)
    calls = []

    def fetch(**kw):
        calls.append(kw["filename"])
        return fixed

    with pytest.raises(ValueError):
        checkpoint(record,"fixed",fetch)
    write_json(file,{"source_run":job["run_id"],"fixed_sha256":digest(fixed),"start_sha256":"initial"})
    assert checkpoint(record,"fixed",fetch)==fixed
    for other in (asdict(jobs()[0]),asdict(development("post","A",0,"timing9"))):
        with pytest.raises(ValueError):
            checkpoint({**record,"config":{"job":other}},"fixed",fetch)
    assert calls==[job["run_id"]+"/fixed.safetensors"]
    assert "fixed" not in record["reload"]["exports"]
