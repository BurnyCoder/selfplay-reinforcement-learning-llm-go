"""Exercise actual decoding control flow using scripted logits without loading Qwen weights."""
from types import SimpleNamespace

import pytest
import torch

from go_study.az_model import LanguagePlayer
from go_study.az_tokens import Codec, question
from go_study.go import State
from go_study.scripted import Quiet
from go_study.verbal import CFG


class Decoder:
    """The first sequence finishes immediately after punctuation, the second keeps reasoning."""

    def __init__(self):
        self.embed_tokens = SimpleNamespace(weight=torch.eye(5))
        self.config = SimpleNamespace(max_position_embeddings=20000)
        self.step = 0
        self.active = [0,1]

    def reorder_cache(self,index):
        assert self.step==3 and index.tolist()==[1]
        self.active = [1]

    def __call__(self,input_ids,attention_mask,position_ids,cache,use_cache):
        assert use_cache
        if not self.step:
            assert cache is None
            assert input_ids.tolist()==[[0,0,1],[1,2,3]]
            assert attention_mask.tolist()==[[0,0,1],[1,1,1]]
            assert position_ids[:,-1].tolist()==[0,2]
        else:
            assert cache is self
            assert input_ids.shape==position_ids.shape==(len(self.active),1)
            assert position_ids[:,-1].tolist()==[self.step+2*i for i in self.active]
        self.step+=1
        logits = torch.full((2,1,5),-1000.)
        for i,end in enumerate((3,140)):
            logits[i,0,(4 if i==0 else 0) if self.step==end else 1]=1.
        return SimpleNamespace(last_hidden_state=logits[self.active],cache=self)


def test_no_length_cap_or_punctuation_stop_in_the_real_generation_loop():
    codec = SimpleNamespace(tok=SimpleNamespace(pad_token_id=0,eos_token_id=4),ends=(4,0),decode=str)
    actor = SimpleNamespace(codec=codec,device="cpu",log=Quiet(),text=Decoder(),job=SimpleNamespace(seed=1))
    rows = LanguagePlayer._generate(actor,[[1],[1,2,3]])
    assert rows==[[1,1,4],[1]*139+[0]]
    assert actor.text.step==140
    assert "reason_limit" not in CFG and "reason_min" not in CFG


def test_replay_keeps_full_prose_but_does_not_condition_on_the_end_marker():
    codec = Codec()
    prompt = codec.prefix(State(9))
    assert "short" not in question(State(9)) and "one sentence" not in question(State(9))
    answer = codec.ids(" Secure a corner. Then inspect points aa, ee and ii.\n")*100
    eos = codec.tok.eos_token_id
    assert codec.validate(answer+[eos])=="eos"
    for ids,suffix in zip(codec.branches(prompt,answer+[eos]),codec.suffixes,strict=True):
        assert ids==codec.ids(prompt)+answer+suffix
    for invalid in [[],answer,answer+[eos,eos],[eos,1,eos],[-1,eos]]:
        with pytest.raises(ValueError):
            codec.validate(invalid)


def test_pinned_qwen_chat_and_text_endings_are_distinct():
    """Only native terminators are accepted, including the decoder's end-of-text."""
    import json

    from go_study.encoding import snapshot

    codec = Codec()
    config = json.loads((snapshot("post")/"config.json").read_text())["text_config"]
    end = config["eos_token_id"]
    assert end==codec.tok.pad_token_id and end!=codec.tok.eos_token_id
    assert codec.ends==(codec.tok.eos_token_id,end)
    assert [codec.decode([x]) for x in codec.ends]==["<|im_end|>","<|endoftext|>"]
    for marker in codec.ends:
        assert codec.validate([1,marker])=="eos"
        with pytest.raises(ValueError):
            codec.validate([1,marker,codec.tok.eos_token_id])
