"""Numerical and game-level tests for the two distinct policy-improvement operators."""
from types import SimpleNamespace

import numpy as np
import pytest

from go_study.go import State, replay
from go_study.search import Node, backup, choose, schedule, softmax


def blank(states):
    """Scripted neutral actor, including illegal logits, for analytical fixtures."""
    return np.zeros((len(states), states[0].pass_move + 1)), np.zeros(len(states))


def test_short_puct_all_neutral():
    result, = choose([State(9)], blank, [9], "puct", train=False)
    assert result.visits.sum() == 16 and np.count_nonzero(result.visits) == 16
    assert result.evaluations == 17 and result.value == 0
    assert result.probabilities.sum() == pytest.approx(1)


def test_gumbel_allocates_but_keeps_unseen_mass():
    result, = choose([State(9)], blank, [91], "gumbel", train=True)
    assert sorted(result.visits[result.visits>0]) == [1,1,1,1,2,2,4,4]
    np.testing.assert_allclose(result.target, np.full(82, 1/82))
    assert result.visits[result.move] == 4
    assert schedule(1, 16) == tuple(range(16))
    assert schedule(3, 16) == (0,0,0,1,1,1,2,2,3,3,4,4,5,5,6,6)


def test_sign_and_terminal_values():
    # A pass, then White passes with no stones on the board. White wins by komi.
    first = Node(State(7), np.zeros(50), 0.1)
    second = Node(State(7).play(49), np.zeros(50), 0)
    backup([(first,49),(second,49)], -1.0)
    assert first.q[49] == -1 and second.q[49] == 1
    backup([(first,0)], 0.75)
    assert first.q[0] == -0.75
    calls = []

    def passer(states):
        assert not any(s.done for s in states)
        calls.extend(states)
        logits, values = blank(states)
        logits[:, -1] = 100
        return logits, values

    end, = choose([second.state], passer, [13], "puct")
    assert end.move == 49 and end.evaluations == len(calls) == 1
    assert end.visits[-1] == 16 and end.q[-1] == 1


@pytest.mark.parametrize("kind", ["direct", "puct", "gumbel"])
def test_legality_and_batch_equivalence(kind):
    states = [replay(7, m) for m in ((0,), (0,1), (0,1,4))]
    seeds = [14,22,91]

    def scripted(batch):
        # Occupied A1 is still the top raw logit. Every visited descendant must mask it.
        assert all(s.moves.count(0) == 1 for s in batch)
        logits, values = blank(batch)
        logits[:,0] = 1000
        logits[:,2:] = np.arange(48)*0.02
        return logits, values

    batched = choose(states, scripted, seeds, kind, train=kind!="direct")
    for s, seed, result in zip(states, seeds, batched, strict=True):
        one, = choose([s], scripted, [seed], kind, train=kind!="direct")
        assert result.move == one.move and s.legal[one.move]
        assert not result.target[~s.legal].any() and not result.visits[~s.legal].any()
        assert result.target.sum() == pytest.approx(1)
        np.testing.assert_array_equal(result.visits, one.visits)
        np.testing.assert_allclose(result.target, one.target)
    with pytest.raises(ValueError):
        choose([replay(7,[49,49])], scripted, [1], kind)


def test_reference_mctx():
    """Compare exact visit schedule and value transforms to the optional original JAX library."""
    pytest.importorskip("mctx")
    import jax.numpy as jnp
    from mctx._src import qtransforms, seq_halving

    for count in range(1,9):
        assert schedule(count,16) == seq_halving.get_sequence_of_considered_visits(count,16)
    n = Node(State(7), np.linspace(-1,1,50), 0.325)
    for i, ret in [(2,-0.5),(1,0.2),(1,0.4),(4,-0.9)]:
        backup([(n,i)],ret)
    tree = SimpleNamespace(children_visits=jnp.asarray(n.visits[None,:]), qvalues=lambda _:jnp.asarray(n.q),
                           node_values=jnp.array([n.mean]), raw_values=jnp.array([n.value]),
                           children_prior_logits=jnp.asarray(n.logits[None,:]))
    np.testing.assert_allclose(n.scaled(), qtransforms.qtransform_by_parent_and_siblings(tree,0),atol=2e-6)
    q = qtransforms.qtransform_completed_by_mix_value(tree,0,value_scale=1.)
    np.testing.assert_allclose(n.completed(), q,atol=1e-5)
    np.testing.assert_allclose(n.improved(), softmax(n.logits+np.asarray(q)),atol=1e-6)
