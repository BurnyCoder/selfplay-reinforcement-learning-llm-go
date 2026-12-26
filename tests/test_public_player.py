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
