"""Frozen comparison with the independently written reference at Git revision 50923a5."""
import hashlib

import numpy as np

from go_study.go import State, replay
from go_study.search import choose


def actor(states):
    """Supply changing values and state-specific preferences without any model or game data."""
    x = np.arange(82,dtype=float)
    signs = np.array([s.turn for s in states])
    shifts = np.array([sum(s.moves)%37 for s in states])
    return np.sin((x[None,:]+shifts[:,None])*.31)*2.1, np.cos(shifts*.33)*signs


def decisions():
    """The same serial traversal count under noise-free matches and exploratory self-play."""
    batch = [State(9),replay(9,[0,1,25,9,21,81]),replay(9,[3,5,8,7,10,6,9,30])]
    for k in range(24):
        for train in (False,True):
            for d in choose(batch,actor,[k,k+71,k+102],"alphazero",train=train,trials=16):
                yield np.r_[d.move,d.evaluations,d.visits,d.target,d.q,d.probabilities]


def test_decisions_match_preintegration_reference():
    """The older implementation produced these two hashes before replacing it with Hu's tree."""
    rows = np.stack(list(decisions()))
    assert rows.shape==(144,330)
    # Serialize each output as a double. Standardize signed zeros in the rounded mean returns.
    for values,expected in [
        (rows[:,:166],"c2bd52629194a595813b096f544f91a8a351dd78e46c428ebd1b60792a10d98e"),
        (np.round(rows[:,166:],10)+0.,"c94270a4d0c452da62be7aab53d83b2d2328b799d0c663670d280a755d1e0e34")]:
        assert hashlib.sha256(values.astype("<f8").tobytes()).hexdigest()==expected
