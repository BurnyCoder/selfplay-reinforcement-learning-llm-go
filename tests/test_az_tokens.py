"""Protocol tests use frozen tokenizer files, symbolic search and tiny synthetic tensors only."""
import numpy as np
import pytest
import torch

from go_study.az_tokens import Codec, point, question, scores
from go_study.go import State, coordinate
from go_study.learning import loss_terms
from go_study.search import Node, choose
from go_study.verbal import CFG


def test_point_axis_and_exact_natural_vocabulary():
    assert [point(a) for a in (0, 8, 40, 72, 80, 81)] == ["ai","ii","ee","aa","ia","pass"]
    assert coordinate(9,8) == "J1"
    with pytest.raises(ValueError):
        point(-1)
    codec = Codec()
    assert len(set(codec.moves+codec.outcomes)) == 85
    assert codec.moves[-1] == 1440
    assert codec.outcomes == [3063,3902,4557]
    s = State(9).play(0).play(81)
    assert "Black" in question(s) and "pass" in question(s) and "i X" in question(s)
    reason = codec.ids(" Connect my stones.")
    prompt = codec.prefix(s)
    assert " Connect my stones." == codec.decode(reason)
    assert codec.validate(reason) == "period"
    assert codec.validate(codec.ids(" Go")*CFG["reason_limit"]) == "limit"
    assert codec.branches(prompt,reason) == [codec.ids(prompt+" Connect my stones."+k)
                                            for k in ("\nMove:","\nOutcome:")]
    for invalid in [[],codec.ids(" 6."),codec.ids(" Go."),reason+reason,codec.ids(" unfinished")]:
        with pytest.raises(ValueError):
            codec.validate(invalid)


def test_two_forks_match_dense_vocabulary_and_backpropagate():
    # An explicit dense head is the independent reference for the efficient selected-row projection.
    h = torch.randn(4,8,requires_grad=True)
    vocab = torch.randn(28,8)
    moves, outcomes = torch.tensor([1,20,7]), torch.tensor([4,3,6])
    logits, value, wdl = scores(h, vocab, moves, outcomes)
    dense = h @ vocab.T
    torch.testing.assert_close(logits,dense[::2][:,moves])
    expected = dense[1::2][:,outcomes].softmax(-1)
    torch.testing.assert_close(wdl,expected)
    torch.testing.assert_close(value,expected[:,0]-expected[:,2])
    legal = torch.tensor([[True,False,True],[True,True,True]])
    terms = loss_terms(logits,value,legal,torch.tensor([[.25,0,.75],[0,1.,0.]]),torch.tensor([1.,-1.]))
    terms["loss"].backward()
    assert (h.grad.norm(dim=-1)>0).all()
    assert not vocab.requires_grad


def test_raw_puct_handles_unseen_actions_and_signs():
    s = State(9).play(0).play(81)
    from go_study.az_search import AlphaTree

    tree = AlphaTree(Node(s,np.zeros(82),.9),42,False,16)
    tree.node.N = tree.node.child_N[1] = 1
    tree.node.child_W[1] = -.01
    tree.node.child_P.fill(0)
    tree.node.child_P[1:3] = [.4,.6]
    pending, _ = tree.descend()
    assert pending.moves[-1]==2

    def predict(states):
        x = np.zeros((len(states),82))
        x[:,-1]=100.
        return x, np.full(len(states),.30)

    win, odd = choose([s,State(9)],predict,[1,2],"alphazero",trials=1)
    assert win.move==81 and win.q[81]==1 and odd.q[81]==pytest.approx(-.30)
    for training in [True,False]:
        d, = choose([s],predict,[61],"alphazero",train=training,trials=16)
        np.testing.assert_array_equal(d.target,d.visits/16)
        assert d.visits.sum()==16 and d.visits[d.move]>0 and d.visits[0]==0
        assert d.move==81 and d.q[81]==1
