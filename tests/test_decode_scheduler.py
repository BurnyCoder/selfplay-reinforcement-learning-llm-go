"""The active scheduler is a network delivery change, not an extra traversal or a new reward."""
import numpy as np
import torch

from go_study.az_model import LanguagePlayer
from go_study.go import State
from go_study.search import choose


class Synthetic:
    """Use one injected completion per step. No read can complete out of turn."""
    search_batch = LanguagePlayer.search_batch

    def __init__(self):
        self.memo,self.sizes = {},[]
        self.codec = self
        self.answers = None
        self.stream = True

    def eval(self):
        return self

    def prefix(self,state):
        return state.moves

    def predict(self,states):
        raise AssertionError("The secondary synchronous route must remain unused")

    def predictions(self,states,fresh):
        assert not torch.is_grad_enabled()
        self.sizes.append(len(states))
        assert not fresh and all(self.prefix(s) in self.memo for s in states)
        return baseline(states)


def baseline(states):
    return np.zeros((len(states),82)),np.array([np.sin(sum(s.moves)) for s in states])


def test_queue_applies_to_training_and_pairwise_matches(monkeypatch):
    from go_study.decode_flow import Queue

    def ready(queue,pending):
        i = max(pending)
        queue.actor.memo[pending[i].moves] = True
        return [i]

    monkeypatch.setattr(Queue,"ready",ready)
    for training in [False,True]:
        model = Synthetic()
        states = [State(9),State(9).play(81)]
        a = choose(states,model.predict,[7,9],"alphazero",training,4)
        b = choose(states,baseline,[7,9],"alphazero",training,4)
        assert model.sizes==[1]*sum(x.evaluations for x in b)
        for actual,ref in zip(a,b,strict=True):
            assert actual.move==ref.move and np.array_equal(actual.visits,ref.visits)
            assert np.array_equal(actual.q,ref.q)
