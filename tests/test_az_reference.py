"""Check the AlphaZero method against the Science supplement before Qwen is used."""
import math

import numpy as np
import pytest
import torch

from go_study.az_model import LanguagePlayer
from go_study.az_replay import draw
from go_study.az_tokens import history
from go_study.go import State, replay
from go_study.search import Node, Tree
from go_study.verbal import CFG


def test_score_noise_and_temperature_schedule():
    rng = np.random.default_rng(7)
    root = Node(State(9),np.zeros(82),.6)
    tree = Tree(root,7,"alphazero",True,16)
    expected = .75/82+.25*rng.dirichlet(np.full(82,.03))
    np.testing.assert_allclose(tree.prior,expected)
    assert Tree(root,7,"alphazero",False,16).prior is root.prior
    root.count=16
    root.visits[:2]=[7,9]
    root.q[:2]=[.13,.14]
    scores = root.az_scores(expected,root=True)
    ref = root.q + (math.log((16+19652+1)/19652)+1.25)*expected*4/(root.visits+1)
    np.testing.assert_allclose(scores,ref,rtol=1e-14)
    assert CFG["sampling_moves"]==30
    for ply in (0,29,30,31):
        root.state = State(9,moves=(1,)*ply)
        decisions = [Tree(root,s,"alphazero",True,16).decide() for s in range(50)]
        assert {d.move for d in decisions}==({0,1} if ply<30 else {1})
        assert all(d.target[0]==7/16 for d in decisions)
    assert Tree(root,3,"alphazero",False,16).decide().move==1


def test_replay_is_position_uniform_and_uses_earlier_games():
    games = [{"id":"early","moves":[1,2,3]},{"id":"later","moves":[1]}]
    ids = draw(games,10000,42,2)
    assert ids == draw(games,10000,42,2)
    assert len(set(ids))==4
    assert ids.count("later/0")/len(ids)==pytest.approx(.25,abs=.02)


def test_momentum_with_coupled_l2_on_adapters_only():
    p = torch.nn.Parameter(torch.tensor([2.]))
    actor = type("Synthetic",(),{"learnable":lambda self:{"text.lora_A":p}})()
    opt = LanguagePlayer.optimizer(actor)
    assert isinstance(opt,torch.optim.SGD)
    expected,velocity = 2.,0.
    for grad in (1.,-2.):
        p.grad = torch.tensor([grad])
        opt.step()
        velocity=.9*velocity+grad+.0001*expected
        expected -= .02*velocity
        assert p.item()==pytest.approx(expected)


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
