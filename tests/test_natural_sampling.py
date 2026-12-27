"""Check Qwen's advertised text sampling rule without model inference."""
import numpy as np
import pytest
import torch

from go_study.az_sampling import Sampler
from go_study.registry import RESULTS
from go_study.verbal import CFG


def test_presence_penalty_only_on_generated_tokens_once():
    assert CFG["sampling"]=={"top_k":20,"presence_penalty":2.,"temperature":1.0,
                             "top_p":1.0,"min_p":0.0,"repetition_penalty":1.0}
    model = Sampler([[4,3,2],[4]],91)
    x = torch.arange(24.).repeat(2,1)
    first,idx = model.distribution(x)
    assert idx[0].tolist()==list(range(23,3,-1))
    torch.testing.assert_close(first,x[:,-20:].flip(1).softmax(-1))
    model.observe(torch.tensor([23,5]))
    model.observe(torch.tensor([23,6]))
    p,ids = model.distribution(x)
    adjusted = x.clone()
    adjusted[0,23] -= 2.
    adjusted[1,[5,6]] -= 2.
    torch.testing.assert_close(p,adjusted.gather(1,ids).softmax(-1))
    torch.testing.assert_close(adjusted.gather(1,ids),adjusted.topk(20).values)
    assert x[0,23]==23 and not torch.equal(p,first)


def test_sampling_is_local_to_the_prompt_and_never_ends_by_length():
    a,b = [5,71],[2,5,71]
    both = Sampler([a,b],700)
    one = Sampler([b],700)
    scores = torch.zeros(1,89)
    selected = []
    for _ in range(160):
        together = both.draw(scores.repeat(2,1))
        single = one.draw(scores)
        assert together[1]==single[0]
        selected.append(together.tolist())
    assert len(set(map(tuple,selected)))>20
    # Stable tie order also makes the support of the initial draws auditable.
    assert max(selected[0])<20


def test_unfinished_greedy_replies_never_become_decisions():
    from go_study.az_greedy import greedy
    from go_study.records import read_json

    raw = read_json(RESULTS/"checks"/"language-greedy.json")
    out = greedy(raw)
    assert out["unfinished"]>0 and out["length"]==len(raw["completed"][0]["tokens"])-1
    assert np.isclose(sum(out["policy"]),1)
    raw["checkpoint"]["updates"]=1
    with pytest.raises(ValueError):
        greedy(raw)
