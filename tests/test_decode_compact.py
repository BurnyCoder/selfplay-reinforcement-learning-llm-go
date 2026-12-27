"""Compact only ended rows. Check exact histories, prompt positions and sampling state."""
from types import SimpleNamespace

import torch

from go_study.az_model import LanguagePlayer
from go_study.az_sampling import Sampler
from go_study.scripted import Quiet


def test_compaction_preserves_sampling_streams_and_generated_token_masks():
    prompts = [[2],[4,2],[5],[7]]
    group = Sampler(prompts,1)
    reference = Sampler([prompts[1],prompts[3]],1)
    for _ in range(13):
        draws = group.draw(torch.ones((4,43)))
        assert torch.equal(draws[[1,3]],reference.draw(torch.ones((2,43))))
    group.select([1,3])
    for _ in range(54):
        assert torch.equal(group.draw(torch.ones((2,43))),reference.draw(torch.ones((2,43))))


def test_every_ended_row_leaves_the_attention_cache_immediately():
    class Decoder:
        config = SimpleNamespace(max_position_embeddings=20000)
        embed_tokens = SimpleNamespace(weight=torch.eye(7))
        def __init__(self):
            self.prompts = [[1],[1,1],[1,1,1],[1,1,1,1]]
            self.active = [0,1,2,3]
            self.end = [11,3,121,7]
            self.steps = 0

        def reorder_cache(self,index):
            self.active = [self.active[j] for j in index.tolist()]

        def __call__(self,input_ids,attention_mask,position_ids,cache,use_cache):
            assert use_cache and (cache is self if self.steps else cache is None)
            assert self.active==[j for j,n in enumerate(self.end) if n>self.steps]
            assert attention_mask.sum(1).tolist()==[j+1+self.steps for j in self.active]
            assert position_ids[:,-1].tolist()==[j+self.steps for j in self.active]
            assert len(input_ids)==len(self.active)
            if self.steps:
                assert input_ids[:,0].tolist()==[j+1 for j in self.active]
            self.steps+=1
            logits = torch.full((len(self.active),1,7),-1000.)
            for i,j in enumerate(self.active):
                logits[i,0,((5+j%2) if self.end[j]==self.steps else j+1)]=1.
            return SimpleNamespace(last_hidden_state=logits,cache=self)

    decoder = Decoder()
    codec = SimpleNamespace(tok=SimpleNamespace(pad_token_id=6),ends=(5,6),decode=str)
    actor = SimpleNamespace(text=decoder,device="cpu",job=SimpleNamespace(seed=54),codec=codec,log=Quiet())
    responses = LanguagePlayer._generate(actor,decoder.prompts)
    assert responses==[[j+1]*(n-1)+[5+j%2] for j,n in enumerate(decoder.end)]


def test_all_widths_require_all_comparisons():
    from go_study.decode_check import ALL_WIDTHS, STEPS, decide

    assert ALL_WIDTHS==tuple(range(1,17))
    rows = [{"width":w,"tokens":2*STEPS,"samples":2,"exact":True,
             "eager":[3.]*3,"replay":[2.]*3,"max_abs":0.} for w in ALL_WIDTHS]
    assert decide(rows,ALL_WIDTHS)["enable"]
    assert not decide(rows[:8],ALL_WIDTHS)["enable"]
    rows[8]["exact"] = False
    assert not decide(rows,ALL_WIDTHS)["enable"]
