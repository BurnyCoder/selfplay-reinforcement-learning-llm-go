"""A change in a root policy is not the same event as sampling a different move."""
import numpy as np
import pytest

from go_study.go import State, replay
from go_study.rollout import record
from go_study.root_visits import first_action, observe
from go_study.search import choose


def test_reconstruct_first_traversal_and_probability_mass():
    def predictor(states):
        return np.tile(np.linspace(-1,1,50),(len(states),1)),np.zeros(len(states))

    states = [State(7),replay(7,[3,10,46]),replay(7,[12,3,7,49])]
    seeds = [241,489,912]
    short = choose(states,predictor,seeds,train=True,trials=1)
    actual = choose(states,predictor,seeds,train=True,trials=16)
    for s,seed,one,full in zip(states,seeds,short,actual,strict=True):
        info = record(full,s)
        assert first_action(info,seed)==one.move
        stats = observe(s,full.move,info,seed,16)
        assert stats["mass_elsewhere"]==pytest.approx(np.abs(full.target-one.target).sum()/2)
        assert stats["different_action"]==int(full.move!=one.move)
        assert stats["same_target"]==int(np.array_equal(one.target,full.target))
        assert stats["choices"]==1
        assert stats["terminal"]+full.evaluations==17
        info["legal"].remove(one.move)
        with pytest.raises(ValueError):
            observe(s,full.move,info,seed,16)


def test_one_legal_action_is_excluded():
    # A full board with a single color has no vacant point. Pass remains legal.
    s = State(7,black=(1<<49)-1)
    d = {"source":"pure","legal":[49],"policy":[0]*49+[1],"visits":[0]*49+[16],
         "target":[0]*49+[1],"evaluations":2}
    assert observe(s,49,d,51,16)["choices"]==0


def test_never_visited_first_move_is_an_error():
    s = State(7)
    d = {"source":"pure","legal":list(range(50)),"policy":[1/50]*50,"evaluations":17}
    rejected = first_action(d,233)
    move = (rejected+1)%50
    d.update(visits=[16*int(i==move) for i in range(50)],target=[int(i==move) for i in range(50)])
    with pytest.raises(ValueError,match="first"):
        observe(s,move,d,233,16)
