"""A language turn must be sampled from a real search and match the actual board transition."""
from copy import deepcopy

import numpy as np
import pytest

from go_study.go import State, action, replay
from go_study.rollout import record
from go_study.search import choose
from go_study.verbal import CFG, Grammar, candidates, check_turn, compare, question, rewards


class Tokenizer:
    """Small deterministic tokenizer for CPU tests, retaining one token per coordinate part."""
    pad_token_id = 0

    def __init__(self):
        tokens = ["."," yes"," no"," pass"," I"," defend"," here",","," bad1","bad\n","<tool>"]
        tokens += [" "+c for c in "ABCDEFGHJ"]+list("123456789")+["\nCaptures:","\nMove:"]
        self.ids = {s:i+1 for i,s in enumerate(tokens)}
        self.text = {i:s for s,i in self.ids.items()}

    def encode(self,text,**kwargs):
        return [self.ids[text]]

    def get_vocab(self):
        return {s.replace(" ","Ġ"):i for s,i in self.ids.items()}

    def decode(self,ids,**kwargs):
        return "".join(self.text[i] for i in ids)

    def apply_chat_template(self,chat,**kwargs):
        return "question "+chat[0]["content"]


def fixture():
    """Open, non-forced root with a real Gumbel visit vector."""
    s = State(9)
    choice, = choose([s],lambda rows:(np.zeros((len(rows),82)),np.zeros(len(rows))),[13],
                     "gumbel",train=True,trials=CFG["trials"])
    d = {**record(choice,s),"recommendation":choice.move}
    g = Grammar(Tokenizer())
    options = candidates(s,d)
    move = next(a for a in options if a!="pass")
    pieces = [" I"," defend"," here",".","\nCaptures:"," no","\nMove:"," "+move[0],move[1]]
    tokens = [g.tok.ids[t] for t in pieces]
    logp = [-.1]*4+[None,-.1,None,-.1,-.1]
    d["text"] = g.output(s,d,tokens,logp)
    return g,s,d,action(9,move)


def test_comparison_places_language_only_after_search():
    rows = compare()
    assert [r["name"] for r in rows]==["AlphaGo","AlphaGo Zero","AlphaZero","Qwen pilot","Qwen language player"]
    assert all(r["reason"]=="No" for r in rows[:-1])
    assert "before" in rows[-1]["reason"] and "searched" in rows[-1]["choice"]


def test_one_actual_action_with_visible_prefix_and_no_future_result():
    g,s,d,a = fixture()
    t = d["text"]
    assert t["answer"].startswith("Reason: I defend here.\nCaptures: no\nMove: ")
    assert len(t["answer"].splitlines())==3 and t["correct"]
    assert len(candidates(s,d))==8 and d["visits"][a]>0 and sum(d["visits"])==16
    assert "winner" not in question(s,d).lower()
    check_turn(g,s,a,d,13)
    for k in ("visits","policy","target"):
        other = deepcopy(d)
        other[k] = [0]*len(d[k])
        with pytest.raises(ValueError):
            check_turn(g,s,a,other,13)
    with pytest.raises(ValueError):
        check_turn(g,s,next(a for a,n in enumerate(d["visits"]) if not n),d,13)
    for k,value in (("answer","Move: pass"),("correct",False),("tokens",[]),("logp",[0.]),("prompt","win")):
        bad = deepcopy(d)
        bad["text"][k] = value
        with pytest.raises(ValueError):
            check_turn(g,s,a,bad,13)


def test_grammar_bans_a_second_move_and_forces_only_the_separator():
    g,s,d,a = fixture()
    opts = candidates(s,d)
    assert g.next(d["text"]["tokens"],opts) is None
    ids = g.tok.ids
    first = g.next([],opts)
    assert ids[" bad1"] not in first.ids and ids["<tool>"] not in first.ids
    assert g.next([ids[" here"]]*CFG["reason_limit"],opts).field=="fixed"
    with pytest.raises(ValueError):
        g.output(s,d,d["text"]["tokens"]+[ids[" pass"]],d["text"]["logp"]+[0.])


def test_reward_checks_actual_capture_and_keeps_game_outcome_unchanged():
    # Black at B1 needs A2 to capture a single White stone at A1.
    s = replay(9,[1,0])
    d = {"visits":[0]*82}
    d["visits"][9]=d["visits"][81]=8
    opts = candidates(s,d)
    assert opts["A2"]["features"]==[1,0,0] and opts["pass"]["features"]==[0,0,1]
    good = rewards(1,.25,opts,"A2",True)
    bad = rewards(1,.25,opts,"pass",False)
    assert good["reason"]==bad["reason"]==.75
    assert good["claim"]>good["reason"]>bad["claim"]
    assert good["move"]>good["reason"]>bad["move"]
