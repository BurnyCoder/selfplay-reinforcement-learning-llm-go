"""Independent checks for hard forward digits, the surrogate gradient and causal cue positions."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from go_study.az_numbers import DigitCodec, hard_scores
from go_study.az_tokens import Codec, point
from go_study.go import State
from go_study.learning import loss_terms


@pytest.fixture(scope="module")
def codec():
    return DigitCodec()


def test_rating_prefixes_and_unbounded_answer(codec):
    prompt = Codec().prefix(State(9))
    tokens = codec.ids(" White needs room."*2400)+[codec.ends[0]]
    sequence, = codec.branches(prompt,tokens)
    start = codec.ids(prompt)+tokens[:-1]
    assert sequence[:len(start)]==start
    assert codec.prefix(State(9))==prompt
    # Compare each requested next token with a separate prefix. No preceding answer was fed back.
    assert len(codec.offsets)==83 and len(codec.outcomes)==9
    for i,offset in enumerate(codec.offsets):
        prefix = sequence[:len(start)+offset+1]
        cue = codec.decode(prefix[len(start):])
        if i<82:
            assert cue.endswith(" "+point(i)+":")
        else:
            assert cue.endswith("8 (win):")
        for d,token in enumerate(codec.outcomes):
            assert codec.ids(cue+str(d))==prefix[len(start):]+[token]
            assert codec.decode([token])==str(d)


def test_hard_forward_and_explicit_surrogate_derivative():
    raw = torch.randn(1,83,9,generator=torch.Generator().manual_seed(7))
    raw[:,0] = 0  # exact tie -> lower digit even though the expectation equals four
    raw[:,-1,7] = 4
    raw.requires_grad_()
    policy,v = hard_scores(raw)
    assert torch.equal(policy,raw[:,:82].argmax(-1).float())
    assert policy[0,0]==0 and v.item()==.75
    mask = torch.ones_like(policy,dtype=torch.bool)
    mask[:,2] = False
    target = torch.zeros_like(policy)
    target[0,5],target[0,81] = .25,.75
    objective = loss_terms(policy,v,mask,target,torch.tensor([-1.]))["loss"]
    objective.backward()
    p = policy.detach().masked_fill(~mask,-torch.inf).softmax(-1)
    scale = torch.cat((p-target,2*(v.detach()+1).reshape(1,1)/4),-1)
    d = torch.arange(9)
    r = raw.detach().softmax(-1)
    manual = scale.unsqueeze(-1)*r*(d-(r*d).sum(-1,keepdim=True))
    torch.testing.assert_close(raw.grad,manual,atol=2e-6,rtol=1e-5)
    assert raw.grad[:,2].count_nonzero()==0 and raw.grad[:,0].count_nonzero()>0


def test_token_parse_and_bad_readouts(codec):
    rows = np.zeros((83,9))
    rows[np.arange(83),np.arange(83)%9] = 1
    fields = codec.emit(rows.tolist())
    actual,v = codec.parse(fields)
    assert actual==[i%9 for i in range(82)] and v==-.75
    for i in range(83):
        changed = deepcopy(fields)
        changed["digit_tokens"][i] = codec.outcomes[(i+1)%9]
        with pytest.raises(ValueError):
            codec.parse(changed)
    for k,bad in (("digits","0"*83),("digit_logits",rows[:-1].tolist()),("digit_tokens",[]),
                  ("digit_logits",np.full_like(rows,np.nan).tolist())):
        with pytest.raises(ValueError):
            codec.parse({**fields,k:bad})


def test_hard_value_endpoints_and_nonfinite_rejection():
    rows = torch.zeros(3,83,9)
    rows[torch.arange(3),82,torch.tensor([0,4,8])] = 1
    assert hard_scores(rows)[1].tolist()==[-1.,0.,1.]
    with pytest.raises(ValueError):
        hard_scores(rows[:,:82])
    rows[1,6,6] = torch.nan
    with pytest.raises(ValueError):
        hard_scores(rows)
