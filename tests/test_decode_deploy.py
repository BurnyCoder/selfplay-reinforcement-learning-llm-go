"""Verify safe decoder reuse as unconstrained Qwen replies finish asynchronously."""
from types import SimpleNamespace

import pytest
import torch

from go_study.decode_session import Replay


def test_capacity_is_reused_and_every_live_width_checked():
    checks = []
    log = SimpleNamespace(emit=lambda event,**kwargs:checks.append((event,kwargs)))
    counts = []

    def model(*,input_ids,attention_mask,position_ids,cache,use_cache):
        cache[1] += 1
        return SimpleNamespace(last_hidden_state=input_ids+cache[1],cache=cache)

    class Shared:
        def __init__(self,model,cache,x):
            counts.append("capture")
            self.reset(cache)

        def reset(self,cache):
            self.width = cache[0]
            self.bound = cache

        def step(self,x,mask,positions,cache):
            assert self.bound is cache and self.width==len(x)
            cache[1] += 1
            return x+cache[1]+(len(x)==1)

    session = Replay(log,(1,2,3),factory=Shared,mode="shared")

    def read(n,t,first):
        y,cache = session.step(model,torch.zeros((n,1)),None,None,[n,t],first=first)
        assert cache==[n,t+1] and torch.equal(y,torch.full_like(y,t+1))

    read(3,4,True)
    session.compact()
    read(2,5,False)
    read(3,13,True)
    session.compact()
    read(1,14,False)  # Deliberately wrong. Use the clean eager result.
    assert counts==["capture"]
    assert [(x["width"],x["matched"]) for _,x in checks]==[(3,True),(2,True),(1,False)]
    assert not session.enabled and session.decoder is None
    read(3,7,True)
    assert counts==["capture"]
    with pytest.raises(ValueError):
        session.step(model,torch.ones((1,2)),None,None,[],first=False)
