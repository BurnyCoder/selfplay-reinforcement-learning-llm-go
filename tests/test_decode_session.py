"""Check when the optional replay is allowed and how the fallback returns the true prior cache."""
from types import SimpleNamespace

import pytest
import torch

from go_study.decode_session import Replay


class Record:
    def __init__(self):
        self.events = []

    def emit(self,event,**kwargs):
        self.events.append((event,kwargs))


class Eager:
    def __call__(self,input_ids,attention_mask,position_ids,cache,use_cache):
        assert use_cache
        cache.append(input_ids.item())
        return SimpleNamespace(last_hidden_state=input_ids+1,cache=cache)


class Fake:
    fail = False

    def __init__(self,model,cache,x):
        self.width = len(x)
        self.reset(cache)

    def reset(self,cache):
        self.cache = cache

    def step(self,x,mask,positions,cache):
        assert cache is self.cache
        cache.append(x.item())
        return x+(2 if self.fail else 1)


def test_one_exact_check_per_capture_including_restored_weights():
    r = Replay(Record(),(1,),factory=Fake)
    x = torch.tensor([[2]])
    for _ in range(2):
        history = [1]
        h,k = r.step(Eager(),x,None,None,history,first=True)
        assert k==[1,2] and h.item()==3
        assert r.step(Eager(),x,None,None,k,first=False)[1]==[1,2,2]
    assert len(r.log.events)==1
    r.clear()
    r.step(Eager(),x,None,None,[],first=True)
    assert len(r.log.events)==2


def test_wrong_first_step_fails_closed_for_that_shape():
    class Bad(Fake):
        fail = True
    r = Replay(Record(),(1,),factory=Bad)
    x = torch.tensor([[8]])
    y,cache = r.step(Eager(),x,None,None,[4],first=True)
    assert y.item()==9 and cache==[4,8] and 1 not in r.enabled
    assert r.step(Eager(),x,None,None,cache,first=False)[1]==[4,8,8]
    assert r.log.events[0][1]["matched"] is False
    with pytest.raises(ValueError):
        r.step(Eager(),torch.tensor([[2,3]]),None,None,[],first=True)
