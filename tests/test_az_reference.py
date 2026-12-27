"""Check the AlphaZero method against the Science supplement before Qwen is used."""
import math

import numpy as np
import pytest
import torch

from go_study.az_model import LanguagePlayer, specification
from go_study.az_replay import draw
from go_study.az_search import AlphaTree
from go_study.az_tokens import history
from go_study.go import State, replay
from go_study.search import Node, choose
from go_study.verbal import CFG


def test_score_noise_and_temperature_schedule():
    rng = np.random.default_rng(7)
    root = Node(State(9),np.zeros(82),.6)
    tree = AlphaTree(root,7,True,16)
    expected = .75/82+.25*rng.dirichlet(np.full(82,.03))
    node = tree.node
    np.testing.assert_allclose(node.child_P,expected)
    np.testing.assert_array_equal(AlphaTree(root,7,False,16).node.child_P,root.prior)
    node.N=16
    node.child_N[:2]=[7,9]
    node.child_W[:2]=[-.13*7,-.14*9]
    scores = -node.child_Q()+node.child_U(19652,1.25)
    q = np.zeros(82)
    q[:2] = [.13,.14]
    ref = q + (math.log((16+19652+1)/19652)+1.25)*expected*4/(node.child_N+1)
    np.testing.assert_allclose(scores,ref,rtol=1e-14)
    assert CFG["sampling_moves"]==30
    for ply in (0,29,30,31):
        root.state = State(9,moves=(1,)*ply)
        decisions = [tree.decide() for _ in range(50)]
        assert {d.move for d in decisions}==({0,1} if ply<30 else {1})
        assert all(d.target[0]==7/16 for d in decisions)
    root.state = State(9)
    tree.train=False
    assert tree.decide().move==1


def test_reused_alpha_zero_search_counts_all_traversals_and_masks_before_noise(monkeypatch):
    from go_study import hu_mcts
    from go_study.publication import allowed

    assert allowed("src/go_study/hu_mcts.LICENSE")
    state = replay(9,[1,5,7])
    prediction = Node(state,np.zeros(82),.5)
    tree = AlphaTree(prediction,75,True,16)
    assert tree.node.N==0 and tree.node.is_expanded
    assert tree.node.child_P.sum()==pytest.approx(1)
    assert not tree.node.child_P[~state.legal].any()
    calls = []
    actual = hu_mcts.backup

    def counted(node,value):
        calls.append(value)
        actual(node,value)

    def fake(states):
        return np.zeros((len(states),82)),np.full(len(states),.6)

    monkeypatch.setattr(hu_mcts,"backup",counted)
    one,two = choose([state,State(9)],fake,[42,43],"alphazero",train=True,trials=16)
    assert len(calls)==32 and one.visits.sum()==two.visits.sum()==16
    np.testing.assert_array_equal(one.visits,choose([state],fake,[42],"alphazero",train=True,trials=16)[0].visits)
    assert not one.visits[~state.legal].any()


def test_replay_is_position_uniform_and_uses_earlier_games():
    games = [{"id":"early","moves":[1,2,3]},{"id":"later","moves":[1]}]
    ids = draw(games,10000,42,2)
    assert ids == draw(games,10000,42,2)
    assert len(set(ids))==4
    assert ids.count("later/0")/len(ids)==pytest.approx(.25,abs=.02)


def test_adamw_on_adapters_only():
    """Compare bias-corrected moments and independent decay against the scalar update."""
    p = torch.nn.Parameter(torch.tensor([2.],dtype=torch.float64))
    actor = type("Synthetic",(),{"learnable":lambda self:{"text.lora_A":p},"job":specification().job})()
    opt = LanguagePlayer.optimizer(actor)
    assert isinstance(opt,torch.optim.AdamW)
    assert CFG["optimizer"]=="AdamW"
    expected,m,v = 2.,0.,0.
    for step,grad in enumerate((0.,1.,-2.,0.),1):
        p.grad = torch.tensor([grad],dtype=p.dtype)
        opt.step()
        m,v = .9*m+.1*grad, .999*v+.001*grad**2
        expected *= 1-1e-4*.01
        expected -= 1e-4*(m/(1-.9**step))/(math.sqrt(v/(1-.999**step))+1e-8)
        assert p.item()==pytest.approx(expected,rel=1e-13)
        assert opt.state[p]["exp_avg"].item()==pytest.approx(m)
        assert opt.state[p]["exp_avg_sq"].item()==pytest.approx(v)


def test_history_reconstructs_seven_prior_positions_including_captures_and_passes():
    # A1 is captured with A2. Both the removed stone and the new stone must be undoable.
    state = replay(9,[0,1,25,9,21,81,56,60,10])
    past = history(state)
    assert len(past)==7 and past[3]=="pass"
    table = {chr(97+x)+chr(97+8-y):y*9+x for x in range(9) for y in range(9)}
    black,white = state.stones
    for i,changes in enumerate(past,1):
        for item in changes.split() if changes!="pass" else ():
            bit = 1<<table[item[1:]]
            black = black|bit if item[0]=="X" else black & ~bit
            white = white|bit if item[0]=="O" else white & ~bit
        assert (black,white)==replay(9,state.moves[:-i]).stones
