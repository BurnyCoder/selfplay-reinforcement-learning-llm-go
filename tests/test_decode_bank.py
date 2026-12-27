"""A reused allocation must not mix two leaf histories or change the execution width."""
from types import SimpleNamespace

import pytest
import torch

from go_study.decode_bank import Bank, view
from go_study.decode_partition import shared_cache


def layer(n):
    return SimpleNamespace(conv_states={0:torch.arange(n*3).reshape(n,3)},
                           recurrent_states={0:torch.arange(n*4).reshape(n,2,2)},
                           cumulative_length_linear=torch.tensor(11),record_past=False)


def test_same_storage_different_width_and_independent_counters():
    base = shared_cache(SimpleNamespace(layers=[layer(1),None]),16)
    a = view(base,4)
    b = view(base,3)
    for name in ("conv_states","recurrent_states"):
        u,v = [getattr(x.layers[0],name)[0] for x in (a,b)]
        assert len(u)==4 and len(v)==3
        assert u.data_ptr()==v.data_ptr()
    a.layers[0].cumulative_length_linear.fill_(8)
    assert b.layers[0].cumulative_length_linear.item()==0
    assert a.layers[1] is None
    with pytest.raises(ValueError):
        view(base,17)


def test_rebinding_after_active_width_changes(monkeypatch):
    from go_study import decode_bank

    class Demo:
        def __init__(self,model,cache,x,capacity,*,bank):
            self.width = capacity
            assert capacity==len(x)
            self.reset(cache)

        def reset(self,cache):
            self.tag = cache.tag

    monkeypatch.setattr(decode_bank,"Partition",Demo)
    monkeypatch.setattr(torch.cuda,"Stream",object)
    monkeypatch.setattr(torch.cuda,"graph_pool_handle",object)
    cache = SimpleNamespace(layers=[layer(5),None],tag=0)
    model = object()
    bank = Bank(model,cache,16)
    a = bank(model,cache,range(5))
    cache.tag = 11
    b = bank(model,cache,range(3))
    cache.tag = 12
    c = bank(model,cache,range(5))
    assert a is c and a is not b and a.tag==12 and b.tag==11
    with pytest.raises(ValueError):
        bank(object(),cache,range(5))
    with pytest.raises(ValueError):
        bank(model,cache,range(17))

def test_only_first_use_per_width_is_checked_and_clear_releases_the_bank(monkeypatch):
    from go_study import decode_bank
    from go_study.decode_session import Replay

    records = []
    objects = []

    class Stub:
        def __init__(self,model,cache,n):
            objects.append(self)

        def __call__(self,model,cache,x):
            def step(x,mask,pos,cache):
                cache[0] += 1
                return x*2
            return SimpleNamespace(width=len(x),reset=lambda c:None,step=step)

    def eager(*,input_ids,cache,**kw):
        cache[0] += 1
        return SimpleNamespace(last_hidden_state=input_ids*2,cache=cache)

    monkeypatch.setattr(decode_bank,"Bank",Stub)
    log = SimpleNamespace(emit=lambda kind,**values:records.append((kind,values)))
    replay = Replay(log,(1,2),mode="bank")
    for width in (2,1,2):
        history = [0]
        x = torch.arange(width)[:,None]
        h,k = replay.step(eager,x,None,None,history,first=True)
        assert k==[1] and torch.equal(h,x*2)
        replay.compact()
    assert [r["width"] for _,r in records]==[2,1]
    assert len(objects)==1 and replay.bank is objects[0]
    replay.clear()
    assert replay.bank is None and not replay.checked
    replay.step(eager,torch.tensor([[2]]),None,None,[0],first=True)
    assert len(objects)==2 and len(records)==3
