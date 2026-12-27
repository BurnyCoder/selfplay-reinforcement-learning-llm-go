"""CPU contract for the numeric player. No checkpoint is loaded here."""
from copy import deepcopy
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from go_study.az_match import bank_for, plan
from go_study.az_model import LanguagePlayer, codec_for, specification, verify_decision
from go_study.go import State
from go_study.openings import family
from go_study.rollout import record
from go_study.scripted import Quiet
from go_study.search import choose
from go_study.verbal import DIGIT_RUN, NAME, NUMBERS


class Prefix(torch.nn.Module):
    """Integer cumulative sums give an exact causal reference at each independent prefix."""

    def __init__(self,n):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(n,3)
        with torch.no_grad():
            self.embed_tokens.weight.copy_(torch.arange(n*3).reshape(n,3)%5-2)

    def forward(self,input_ids,use_cache):
        assert use_cache is False
        return SimpleNamespace(last_hidden_state=self.embed_tokens(input_ids).cumsum(1))


@pytest.fixture(scope="module")
def actor():
    a = LanguagePlayer.__new__(LanguagePlayer)
    torch.nn.Module.__init__(a)
    a.job = specification(DIGIT_RUN).job
    a.codec = codec_for(a.job.run_id)
    a.device = torch.device("cpu")
    a.log = Quiet()
    a.text = Prefix(a.codec.vocab_size)
    a.outcomes = torch.tensor(a.codec.outcomes)
    a.memo = {}
    a.answers = None
    def answer(rows,*,on_end=None):
        replies = [a.codec.ids(" Assess my liberties.")+[a.codec.ends[0]] for _ in rows]
        if on_end:
            for i,words in enumerate(replies):
                on_end(i,words)
        return replies
    a._generate = answer
    return a


def test_same_seed_and_budgets_but_separate_panels():
    plain,numeric = specification(),specification(DIGIT_RUN)
    assert numeric.job.arm=="N" and numeric.job.run_id==NUMBERS["run"]
    assert plain==replace(numeric,job=replace(numeric.job,arm="L",run_id=NAME))
    assert numeric.job.output=="language" and numeric.job.search=="alphazero"
    assert numeric.job.seed==plain.job.seed
    from go_study.go import replay

    seen = set()
    for name in (NAME,DIGIT_RUN):
        for label in ("primary","repeat","uniform"):
            rows = bank_for(label,name)
            assignments = plan(label,name)
            assert [r["opening"] for r in assignments[0]]==[list(h) for h in rows]
            assert len(assignments)==2
            for row in rows:
                key = family(replay(plain.size,row))
                assert key not in seen
                seen.add(key)
    assert asdict(numeric)["job"]["block_one"]=="pure"


def test_causal_forward_equals_queries_and_keeps_answers_separate(actor):
    c = actor.codec
    prompts = [{"prompt":c.prefix(s),"tokens":c.ids(answer)+[c.ends[0]]}
               for s,answer in [(State(9),"A."),(State(9).play(0)," Consider a group."*18)]]
    scores,values = actor(*actor.inputs(prompts))
    assert scores.shape==(2,82) and values.shape==(2,)
    for i,query in enumerate(prompts):
        branch, = c.branches(query["prompt"],query["tokens"])
        begin = len(branch)-len(c.suffixes[0])
        for j,k in enumerate(c.offsets):
            x = torch.tensor([branch[:begin+k+1]])
            h = actor.text(x,False).last_hidden_state[0,-1]
            logits = actor.text.embed_tokens.weight[actor.outcomes]@h
            torch.testing.assert_close(actor.latest_digit_logits[i,j],logits,rtol=0,atol=0)
    (scores.mean()+values.mean()).backward()
    assert actor.text.embed_tokens.weight.grad is not None


def test_real_tree_reads_hard_digits_and_one_action(actor):
    state = State(9).play(8)
    d, = choose([state],actor.predict,[492],"alphazero",train=True,trials=16)
    row = record(d,state)
    assert "wdl" not in row["text"] and "digit_tokens" in row["text"]
    assert d.probabilities[8]==0 and d.visits[d.move]>0
    assert actor.codec.parse(row["text"])[1]==d.value
    verify_decision(actor.codec,state,row,d.move,16)
    for key in ("digits","digit_tokens","logits","value"):
        wrong = deepcopy(row)
        if key=="value":
            wrong[key] += .125
        elif key=="digits":
            wrong["text"][key] += "2"
        else:
            wrong["text"][key][8] += 1
        with pytest.raises(ValueError):
            verify_decision(actor.codec,state,wrong,d.move,16)
    # Verify the policy directly from the decoded digits on the legal set only.
    hard = np.array([int(v) for v in row["text"]["digits"][:-1]])
    x = np.exp(hard[state.legal])
    np.testing.assert_allclose(d.probabilities[state.legal],x/x.sum(),atol=1e-14)
