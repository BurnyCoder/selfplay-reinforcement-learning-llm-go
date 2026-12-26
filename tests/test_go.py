"""Board-rule and leakage counterexamples for both sizes. All moves use GTP orientation."""
import random

import numpy as np
import pytest

from go_study.go import State, action, coordinate, replay, transform, verify_replay
from go_study.openings import bank, family, history_key
from go_study.registry import DESIGN


def position(moves, size=7):
    """Build only reachable positions, including any passes needed for color order."""
    return replay(size, [action(size, m) for m in moves.split()])


@pytest.mark.parametrize("size,komi", [(7, 9), (9, 7)])
def test_coordinates_and_pass(size, komi):
    s = State(size)
    for i in range(size**2+1):
        assert action(size, coordinate(size, i)) == i
    for bad in ["I1", "K1", "A0", "A10", "resign", "-1"]:
        with pytest.raises(ValueError):
            action(size, bad)
    assert s.legal.all() and s.turn == 1
    end = s.play(size**2).play(size**2)
    assert end.done and end.margin == -komi and end.winner == -1
    assert not end.legal.any()
    with pytest.raises(ValueError):
        end.play(0)


def test_tie_neutral_and_color_signs():
    s = position("A1 pass B1 pass C1 pass D1 pass E1 pass F1 pass G1 pass A2 pass B2 pass C2 G7 pass pass")
    assert s.margin == 0 and s.winner == 0
    assert position("A1 pass pass").margin == 40
    assert position("A1 B1 pass pass").margin == -9
    assert verify_replay(s.size, s.moves) == 0


def test_superko_full_history_and_legal_self_capture():
    a = position("pass A2 A1 B2 pass C1")
    b = position("pass A2 pass B2 pass C1 A1 pass")
    assert a.stones == b.stones and a.turn == b.turn
    assert a.legal[1] and not b.legal[1]
    assert a.play(1).black == 0
    with pytest.raises(ValueError):
        b.play(1)
    assert not position("pass A2 pass B1").legal[0]
    assert a.black == 1 and not a.done


def test_ko_capture_and_branch_isolation():
    parent = position("A2 A3 B1 C3 C2 B4 pass B2")
    ko = parent.play(action(7, "B3"))
    assert not ko.legal[action(7, "B2")]
    assert ko.white.bit_count() == parent.white.bit_count() - 1
    assert ko.black.bit_count() == parent.black.bit_count() + 1
    assert parent.play(action(7, "G7")).white == parent.white
    assert ko.play(action(7, "G7")).play(action(7, "G6")).legal[action(7, "B2")]


@pytest.mark.parametrize("size", [7, 9])
def test_sgfmill_and_symmetries(size):
    rng = random.Random(159)
    state = State(size)
    for _ in range(100):
        if state.done:
            break
        sampled = rng.choice(np.flatnonzero(state.legal).tolist())
        state = state.play(sampled)
        assert verify_replay(size, state.moves, require_terminal=False) == state.margin
    for symmetry in range(8):
        t = transform(size, symmetry)
        assert sorted(t) == list(range(size**2+1)) and t[-1] == size**2
        clone = replay(size, [t[a] for a in state.moves])
        np.testing.assert_array_equal(clone.legal[list(t)], state.legal)
        assert clone.margin == state.margin
        assert family(state) == family(clone)
        assert history_key(size, state.moves) == history_key(size, clone.moves)


@pytest.mark.parametrize("size", [7, 9])
def test_lock_opening_families(size):
    test, dev = bank(size)
    assert len(test) == len(dev) == 64
    assert all(sum(len(h)==k for h in test)==16 for k in DESIGN["evaluation"]["lengths"])
    assert len({family(replay(size, h)) for h in test+dev}) == 128
    assert len({history_key(size, h) for h in test+dev}) == 128
    assert all(size**2 not in h for h in test+dev)
    assert (test, dev) == bank(size)
