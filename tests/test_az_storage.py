"""Two frozen actors can share the same exact pretraining, never learned LoRA tensors."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from go_study.az_storage import share_frozen


class Projection(nn.Module):
    """Same separation as PEFT's base_layer, lora_A and lora_B."""

    def __init__(self):
        super().__init__()
        self.base_layer = nn.Linear(3,3,bias=False)
        self.lora_A = nn.ModuleDict({"default":nn.Linear(3,1,bias=False)})
        self.lora_B = nn.ModuleDict({"default":nn.Linear(1,3,bias=False)})
        with torch.no_grad():
            self.lora_A.default.weight.fill_(1)
            self.lora_B.default.weight.zero_()

    def forward(self,x):
        return self.base_layer(x)+self.lora_B.default(self.lora_A.default(x))


def pair():
    """Only one adapter starts with a nonzero contribution."""
    a = nn.Module()
    a.text = nn.Sequential(Projection())
    a.replay = SimpleNamespace(bank=None,decoder=None)
    a.memo = {}
    a.requires_grad_(False).eval()
    b = deepcopy(a)
    b.text[0].lora_B.default.weight.fill_(.25)
    return a,b


def test_only_the_frozen_projection_is_reused():
    a,b = pair()
    x = torch.tensor([[2.,1.,-1.]])
    expected = [p.text(x) for p in (a,b)]
    assert not torch.equal(*expected)
    original = [p.text[0].lora_A.default.weight for p in (a,b)]
    result = share_frozen(a,b)
    assert result=={"tensors":1,"bytes":36,"independent_lora":2}
    assert a.text[0].base_layer.weight is b.text[0].base_layer.weight
    assert a.memo is not b.memo
    assert a.text[0].lora_A.default.weight is original[0]
    assert b.text[0].lora_A.default.weight is original[1]
    assert original[0].data_ptr()!=original[1].data_ptr()
    for i in [1,0,1,1,0]:
        assert torch.equal([a,b][i].text(x),expected[i])
    b.text[0].lora_B.default.weight.zero_()
    assert torch.equal(a.text(x),expected[0])


@pytest.mark.parametrize("mistake",["train","grad","weight","dtype","tied","memo","graph","adapter","zero"])
def test_cross_actor_leak_or_unequal_base_fails_before_rebinding(mistake):
    a,b = pair()
    base = b.text[0].base_layer
    untouched = base.weight
    if mistake=="train":
        a.train()
    elif mistake=="grad":
        b.text[0].lora_A.default.requires_grad_(True)
    elif mistake=="weight":
        base.weight[1,1] += .125
    elif mistake=="dtype":
        b.text[0].lora_B.default.double()
    elif mistake=="tied":
        b.text[0].lora_A.default.weight = nn.Parameter(a.text[0].lora_A.default.weight.detach(),requires_grad=False)
    elif mistake=="memo":
        b.memo = a.memo
    elif mistake=="graph":
        b.replay.bank = object()
    elif mistake=="adapter":
        b.text[0].lora_B.default.weight.zero_()
    else:
        a.text[0].base_layer.weight[0,0] = 0.
        base.weight[0,0] = -0.
    with pytest.raises(ValueError):
        share_frozen(a,b)
    assert base.weight is untouched and untouched is not a.text[0].base_layer.weight
