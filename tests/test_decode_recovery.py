"""Interrupt a mixed batch. Reuse completed text only under identical weights and inputs."""
from types import SimpleNamespace

import pytest
import torch

from go_study.az_model import LanguagePlayer
from go_study.az_tokens import Codec
from go_study.go import State
from go_study.records import read_json, write_json
from go_study.scripted import Quiet


def test_recovery_identity_and_missing_or_tampered_answer(tmp_path):
    from go_study.decode_recovery import Answers

    codec = Codec()
    p,q = (codec.prefix(s) for s in (State(9),State(9).play(81)))
    row = codec.ids(" I want to build a group.")+[codec.ends[0]]
    def open_store(weights=2.0,seed=72):
        return Answers(tmp_path,{"A":torch.tensor([weights])},seed,codec)
    store = open_store()
    assert store.read(p) is None
    with pytest.raises(ValueError):
        store.save(p,row[:-1])
    store.save(p,row)
    assert open_store().read(p)==row and store.read(q) is None
    assert open_store(weights=2.01).read(p) is None and open_store(seed=73).read(p) is None
    path = store.path(p)
    raw = read_json(path)
    raw["tokens"][0] += 1
    write_json(path,raw)
    with pytest.raises(ValueError):
        store.read(p)


def test_save_at_eos_and_resume_only_pending_replies(tmp_path):
    from go_study.decode_recovery import Answers

    codec = Codec()
    prompts = [codec.prefix(s) for s in (State(9),State(9).play(81))]
    output = [codec.ids(s)+[codec.ends[0]] for s in [" Play near the corner."," Try the center."]]
    inputs = []
    def generate(rows,*,on_end):
        inputs.append(rows)
        if len(inputs)==1:
            on_end(1,output[1])
            raise RuntimeError("interrupted half-way")
        assert rows==[codec.ids(prompts[0])]
        on_end(0,output[0])
        return [output[0]]

    results = {}
    def actor():
        store = Answers(tmp_path,{"A":torch.zeros(2)},72,codec)
        return SimpleNamespace(codec=codec,log=Quiet(),_generate=generate,answers=store,
                               _read=lambda items:results.update((v["prompt"],v["tokens"]) for v in items))
    with pytest.raises(RuntimeError,match="interrupted"):
        LanguagePlayer._fresh(actor(),prompts)
    assert not results
    LanguagePlayer._fresh(actor(),prompts)
    assert results==dict(zip(prompts,output,strict=True))
    LanguagePlayer._fresh(actor(),prompts)
    assert len(inputs)==2
