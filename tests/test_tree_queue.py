"""Independent tree completions may interleave, but their random draws and parent links cannot."""
import numpy as np
import pytest

from go_study.go import State, replay
from go_study.search import choose
from go_study.tree_queue import drive


def actor(states):
    rows = np.array([s.turn*(2+sum(s.moves)) for s in states])[:,None]
    return np.sin((rows+np.arange(82))*.3), np.tanh(rows[:,0]/77)


@pytest.mark.parametrize("training",[False,True])
def test_one_prediction_in_flight_per_tree_and_exact_seeded_results(training):
    batch = [State(9),replay(9,[81]),replay(9,[1,3,17,81]),State(9),replay(9,[10,20,25,11])]
    seeds = [100,77,32,1,3333]
    for effort in (1,4,16):
        for ordering in (0,-1,None):
            expected = choose(batch,actor,seeds,"alphazero",training,effort)
            completed = 0

            def ready(pending,ordering=ordering):
                # Alternating order across games changes the pending batch size and the time of return.
                nonlocal completed
                indices = list(pending)
                subset = indices[::-1] if ordering is None else [indices[ordering]]
                completed += len(subset)
                return subset

            actual = drive(batch,actor,ready,seeds,training,effort)
            assert completed==sum(d.evaluations for d in expected)
            for a,b in zip(actual,expected,strict=True):
                assert a.move==b.move and a.evaluations==b.evaluations and a.value==b.value
                for field in ("probabilities","visits","q","target"):
                    assert np.array_equal(getattr(a,field),getattr(b,field))


@pytest.mark.parametrize("wrong",[[],[0,0],[1]])
def test_lost_or_misaddressed_replies_cannot_be_accepted(wrong):
    with pytest.raises(ValueError):
        drive([State(9)],actor,lambda pending:wrong,[41],True,2)
