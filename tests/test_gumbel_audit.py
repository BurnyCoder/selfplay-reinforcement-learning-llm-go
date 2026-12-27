"""Audit the move and dense policy independently of the training objective."""
from copy import deepcopy

import numpy as np
import pytest

from go_study.go import State
from go_study.rollout import record
from go_study.search import choose


def actor(states):
    """Fixed smooth scores make a visited winner and an unvisited prior distinguishable."""
    return np.tile(np.linspace(-.8,1,50),(len(states),1)),np.array([.02*len(s.moves) for s in states])


@pytest.mark.parametrize("seed",[17,53])
@pytest.mark.parametrize("trials",[1,2,8,16])
def test_gumbel_reconstructs_targets_actions_and_first_round(seed,trials):
    from go_study.gumbel_audit import verify

    s = State(7).play(0)
    d, = choose([s],actor,[seed],"gumbel",train=True,trials=trials)
    raw = record(d,s)
    assert verify(d.move,raw,trials,seed)==min(8,trials)
    for k in ("visits","q","target","policy"):
        other = deepcopy(raw)
        other[k][d.move] = -2
        with pytest.raises(ValueError):
            verify(d.move,other,trials,seed)
    other = deepcopy(raw)
    other["target"] = (np.array(raw["visits"])/trials).tolist()
    with pytest.raises(ValueError):
        verify(d.move,other,trials,seed)
    with pytest.raises(ValueError):
        verify(0,raw,trials,seed)


def test_single_candidate_does_not_invent_alternatives():
    from go_study.gumbel_audit import verify

    raw = {"visits":[0,16],"target":[0,1.],"policy":[0,1.],"q":[0,-1.],
           "value":-.85,"legal":[1]}
    assert verify(1,raw,16,5)==1
