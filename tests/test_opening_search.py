"""A counterfactual action is scored at a known root, without fabricating a new leaf prediction."""
from copy import deepcopy

import numpy as np
import pytest

from go_study.go import State
from go_study.opening_search import compare_batch
from go_study.rollout import record
from go_study.search import choose


def example(value):
    """Use an intentionally biased value head, and identical priors, at both ends of each edge."""
    states = [State(9)]*4
    seeds = [7,15,37,42]
    calls = []

    def fixture(batch):
        x,y = np.zeros((len(batch),82)),np.full(len(batch),value)
        calls.append({"prompts":[s.prompt for s in batch],"logits":x.tolist(),"values":y.tolist()})
        return x,y

    actual = choose(states,fixture,seeds,"puct",train=True,trials=16)
    records = [(p.move,record(p,s)) for p,s in zip(actual,states,strict=True)]
    return states,seeds,calls,records


def test_value_contribution_to_second_move():
    negative = compare_batch(*example(-.5),16)
    neutral = compare_batch(*example(0.),16)
    positive = compare_batch(*example(.5),16)
    assert negative["decisions"]==4 and negative["repeat"]==4 and negative["changed"]>0
    assert negative["neutral"]==neutral["repeat"]==positive["repeat"]
    assert positive["changed"]==neutral["changed"]==negative["reverse"]==0


def test_replay_rejects_an_extra_call_different_prompt_or_changed_edge_value():
    states,seeds,frames,actual = example(-.5)
    for subset in (frames[:-1],frames+frames[:1]):
        with pytest.raises(ValueError):
            compare_batch(states,seeds,subset,actual,16)
    bad = deepcopy(frames)
    bad[1]["prompts"][0] = "unknown"
    with pytest.raises(ValueError,match="prompt"):
        compare_batch(states,seeds,bad,actual,16)
    bad = deepcopy(actual)
    bad[0][1]["q"][bad[0][0]] += .01
    with pytest.raises(ValueError,match="decision"):
        compare_batch(states,seeds,frames,bad,16)
