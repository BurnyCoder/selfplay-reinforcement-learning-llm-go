"""Cross-validate the independent native rollout rules against the Python referee."""
import random

import numpy as np
import pytest

from go_study.bots import basic, eye
from go_study.go import State, replay
from go_study.uct import inspect_native, uct


def test_tactics_and_eye_exceptions():
    s = replay(7, [1,0])
    assert basic("tactical", s, 9)==7
    corner = replay(7, [1,49,7,49,8,49])
    assert eye(corner, 0)
    assert all(basic("eye", corner, i) != 0 for i in range(100))
    assert not eye(replay(7,[1,49,7,49]),0)
    assert 49 in {basic("uniform", State(7), i) for i in range(500)}


@pytest.mark.parametrize("size", [7,9])
def test_native_successors(size):
    rng = random.Random(476)
    for _ in range(5):
        state = State(size)
        while True:
            legal, margin = inspect_native(state)
            np.testing.assert_array_equal(legal, state.legal)
            assert margin == state.margin
            if state.done:
                break
            state = state.play(rng.choice(list(state.placements)))


def test_adjacent_group_extends_beyond_neighbors():
    """Only part of this connected string touches A1. The frontier must strictly shrink."""
    s = replay(7,[48,1,47,2,46,3])
    assert s.legal[0]
    np.testing.assert_array_equal(inspect_native(s)[0],s.legal)


def test_native_repetition_and_budget():
    for moves in [[49,7,0,8,49,2], [49,7,49,8,49,2,0,49]]:
        board = replay(7, moves)
        np.testing.assert_array_equal(inspect_native(board)[0], board.legal)
    state = State(9)
    first, visits = uct(state, 11)
    assert sum(visits) == 128 and min(visits)>0 and visits[first] == max(visits)
    assert (first,visits)==uct(state, 11)
    s = replay(7,[0,1,7,2,14,9,21,3,28])
    for seed in range(3):
        choice, visits = uct(s, seed)
        assert s.legal[choice] and not np.asarray(visits)[~s.legal].any()
        assert sum(visits)==128
