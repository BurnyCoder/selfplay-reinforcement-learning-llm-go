"""Check bounded temporary allocation without truncating answers or changing model inputs."""
import pytest
import torch

from go_study.decode_memory import batches, checkpoint_training


def test_padded_work_never_splits_or_discards_an_answer():
    rows = [list(range(n)) for n in (1,2,10000,1,3,4,2)]
    parts = list(batches(rows,12))
    assert [len(g) for g in parts]==[2,1,2,1,1]
    assert [row for part in parts for row in part]==rows
    for part in parts:
        assert len(part)==1 or 2*len(part)*max(map(len,part))<=12
    assert list(batches([],12))==[]
    with pytest.raises(ValueError):
        list(batches(rows,0))


def test_recompute_gradients_with_a_frozen_input():
    from torch.utils.checkpoint import checkpoint

    # A tiny differentiable stand-in verifies the keyword actually passed to the wrapper.
    class Layer:
        def activation_checkpointing_enable(self,activation_checkpointing_kwargs):
            self.opts = activation_checkpointing_kwargs
    model = Layer()
    checkpoint_training(model)
    assert model.opts=={"use_reentrant":False}
    b = torch.nn.Parameter(torch.tensor([2.,3.]))
    x = torch.tensor([4.,5.])
    checkpoint(lambda z:z*b,x,**model.opts).sum().backward()
    torch.testing.assert_close(b.grad,x)
