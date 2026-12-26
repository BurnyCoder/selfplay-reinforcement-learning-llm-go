"""No model execution. Verify serialization, masks, loss signs and action row selection."""
import math

import pytest
import torch

from go_study.encoding import BoardCodec, snapshot
from go_study.go import State, replay
from go_study.learning import loss_terms, project_rows


def test_prompts_have_no_future_information():
    s = replay(7, [0, 1, 49])
    assert "turn W last P0 passes 1" in s.prompt
    assert s.prompt.endswith("X O . . . . .\nMove\n")
    assert s.rows[-1][:2] == "XO"
    assert "winner" not in s.prompt


@pytest.mark.parametrize("size", [7,9])
def test_actual_tokenizers(size):
    if not all((snapshot(start)/"tokenizer.json").exists() for start in ("post","base")):
        pytest.skip("Optional pinned Qwen tokenizer snapshots unavailable")
    codec = BoardCodec(size)
    assert len(set(codec.ids)) == size**2+1
    boards = [State(size), replay(size, [size**2]), replay(size, [0,1,size**2])]
    inputs, last = codec.encode([s.prompt for s in boards])
    for s, row, end in zip(boards, inputs, last, strict=True):
        assert row[:end+1] == codec.encode([s.prompt])[0][0]
        codec.verify_suffix(s.prompt)


def test_masked_loss_and_sign():
    logits = torch.tensor([[0.,1000.,0.]], requires_grad=True)
    value = torch.tensor([-0.25], requires_grad=True)
    pi = torch.tensor([[0.75,0.,0.25]])
    legal = torch.tensor([[True,False,True]])
    terms = loss_terms(logits, value, legal, pi, torch.tensor([1.]))
    assert terms["policy"].item() == pytest.approx(math.log(2))
    assert terms["value_mse"].item() == pytest.approx(1.5625)
    terms["loss"].backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[-.25,0.,.25]]))
    assert value.grad.item() == pytest.approx(-2.5)
    for wrong in ([[0.,1.,0.]], [[0.,0.,0.]], [[1.1,0.,-0.1]]):
        with pytest.raises(ValueError):
            loss_terms(logits, value, legal, torch.tensor(wrong), torch.tensor([1.]))


def test_token_projection_and_gradients():
    hidden = torch.arange(24, dtype=torch.float).view(3,8).requires_grad_()
    vocab = torch.arange(160, dtype=torch.float).view(20,8)
    ids = torch.tensor([3,5,12,16,19])
    selected = project_rows(hidden, vocab, ids)
    full = (hidden @ vocab.T)[:, ids]
    torch.testing.assert_close(selected, full)
    torch.testing.assert_close(torch.autograd.grad(selected.sum(), hidden)[0],
                               torch.autograd.grad(full.sum(), hidden)[0])
