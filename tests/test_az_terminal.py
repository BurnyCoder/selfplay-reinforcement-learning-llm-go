"""Rule-based cases for training on exactly provable pass outcomes. No model is loaded."""
from dataclasses import replace

import numpy as np
import pytest

from go_study.az_match import bank_for, plan
from go_study.az_model import specification
from go_study.az_terminal import audit_policy, counts, draw, needed, proof
from go_study.go import replay, verify_replay
from go_study.openings import bank, family, history_key
from go_study.registry import stable_seed
from go_study.verbal import CFG, DIGIT_RUN, NAME, NUMBERS, SOLVER, TERMINAL_RUN


def trials(s,passes):
    """Leave a supported legal alternative unless pass received every visit."""
    n = np.zeros(82,dtype=int)
    n[np.flatnonzero(s.legal)[0]] = 16-passes
    n[-1] = passes
    return n.tolist()


@pytest.mark.parametrize(("moves","passes","target","focus"),[
    ([],3,0,True),              # Black passing allows White to win on the next pass.
    ([],0,0,False),             # Same proof, but no pass visit to remove.
    ([],16,None,False),         # Do not train on an invented placement.
    ([81],3,1,True),            # White wins immediately with another pass.
    ([81],0,None,False),        # The missed win is unvisited.
    ([0],3,0,True),             # White would concede all the territory after two passes.
    ([0,81],2,1,True),          # Now Black can end it immediately.
    ([0,1],14,0,True),          # Black would allow White to win on komi.
    ([0,1,81],16,1,True),       # Only the proven win was searched.
    ([81,0],4,0,True),
    ([81,0,81],3,1,True),
    ([0,1,2],4,.25,False),      # White ahead cannot force a win with a first pass.
    ([0,1,2,81],4,0,True),      # Black can lose immediately and has alternatives.
    ([0,1,2,81],0,0,True),      # Immediately after a pass, even with no pass visit.
])
def test_first_pass_uses_opponents_best_reply_and_second_pass_uses_actual_score(moves,passes,target,focus):
    s = replay(9,moves)
    visits = trials(s,passes)
    d = proof(s,visits)
    assert d.focus==focus and s.legal[-1] and visits[-1]==passes
    if target is None:
        assert d.target is None
        with pytest.raises(ValueError):
            audit_policy(s,visits)
    else:
        assert d.target[-1]==target and sum(d.target)==pytest.approx(1)
        assert not any(p>0 and n==0 for p,n in zip(d.target,visits,strict=True))
        np.testing.assert_array_equal(audit_policy(s,visits),d.target)


def test_tied_territory_and_komi_do_not_prove_a_loss_or_win():
    moves = [23,38,15,45,68,58,70,26,42,40,73,75,57,4,74,35,62,65,51,12,28,46,78,
             59,67,56,66,29,6,37,63,47,8,14,52,36,33,53,1,54,3,31,79,48,18,19,76]
    assert verify_replay(9,moves+[81,81])==0
    for extra in ([],[81]):
        s = replay(9,moves+extra)
        n = trials(s,8)
        d = proof(s,n)
        assert d.target[-1]==.5 and d.focus==bool(extra)
        np.testing.assert_array_equal(d.target,audit_policy(s,n))
    with pytest.raises(ValueError):
        proof(replay(9,[81,81]),n)


def test_transform_preserves_relative_counts_and_rejects_bad_support():
    s = replay(9,[0,1])
    counts = [0,0,2,5]+[0]*77+[9]
    d = proof(s,counts)
    np.testing.assert_array_equal(d.target,[0.,0.,2/7,5/7]+[0.]*78)
    assert counts[-1]==9
    for invalid in ([0]*82,[1]*82,[-1]+[0]*81,[.5]*82,[0]*80):
        with pytest.raises(ValueError):
            proof(s,invalid)


def test_focused_prefix_then_uniform_with_replacement_stays_in_the_first_block():
    # g/0 is an eligible ordinary root. g/1 would be lost if its first pass were answered.
    # g/2 would win with a second pass. There are no expert moves or terminal overrides.
    moves = [0,81,81]
    fixture = {"id":"g","size":9,"moves":moves,"actor_block":0,"winner":1,
               "search":"alphazero","source":"pure","decisions":[
                   {"visits":trials(replay(9,moves[:i]),n)} for i,n in enumerate([0,5,7])]}
    r = np.random.default_rng(stable_seed(43,SOLVER["replay_stream"],1))
    first = r.integers(1,3,size=4)
    other = r.integers(3,size=5)
    order = draw([fixture],9,43,1)
    assert order==[f"g/{v}" for v in [*first,*other]]
    summary = counts([fixture],order)
    assert summary["eligible"]==3 and summary["focused"]==2 and summary["draws"]==9
    assert summary["changed"]==2 and summary["affected_draws"]==sum(k!="g/0" for k in order)
    assert summary["draw_wins"]+summary["draw_losses"]==9
    with pytest.raises(ValueError):
        counts([fixture],["unknown"])
    r = np.random.default_rng(stable_seed(43,SOLVER["replay_stream"],2))
    assert draw([fixture],7,43,2)==[f"g/{v}" for v in r.integers(3,size=7)]
    fixture["decisions"][1]["visits"]=trials(replay(9,[0]),16)
    fixture["decisions"][2]["visits"]=trials(replay(9,[0,81]),0)
    with pytest.raises(ValueError):
        draw([fixture],6,43,1)
    assert draw([fixture],6,43,2)==["g/0"]*6


def test_trigger_requires_complete_pairs_and_both_random_panels():
    def panel(n,w):
        return {"scores":{"wins":w,"games":n,"losses":0,"draws":n-w}}
    bots = {"uniform-start":panel(16,3),"uniform-final":panel(16,1)}
    assert needed({"primary":panel(32,16),**bots})
    assert needed({"primary":panel(32,17),"repeat":panel(32,0),**bots})
    assert not needed({"primary":panel(32,17),"repeat":panel(32,17),**bots})
    for bad in [{"primary":panel(32,15)},{"primary":panel(32,17),**bots},
                {"primary":panel(30,0),**bots},{"primary":panel(32,9),"repeat":panel(32,20),**bots}]:
        with pytest.raises(ValueError):
            needed(bad)


def test_same_seed_and_rules_separate_openings_after_prior_banks():
    a,b = specification(NAME),specification(TERMINAL_RUN)
    assert replace(a,job=replace(a.job,arm="S",run_id=TERMINAL_RUN))==b
    assert SOLVER["curriculum_fraction"]==.5 and SOLVER["shared_block"]==1
    banks = bank(9,(CFG["opening_seed"],NUMBERS["opening_seed"],SOLVER["opening_seed"]))
    known = {family(replay(9,o)) for group in banks[:-1] for o in group}
    prefixes = {history_key(9,o) for group in banks[:-1] for o in group}
    assert TERMINAL_RUN!=DIGIT_RUN
    chosen = []
    for key in ("primary","repeat","uniform"):
        a,b = plan(key,TERMINAL_RUN)
        openings = bank_for(key,TERMINAL_RUN)
        assert [x["opening"] for x in a]==[x["opening"] for x in b]==list(map(list,openings))
        assert set(openings).issubset(banks[-1])
        chosen.extend(openings)
    assert len(set(chosen))==40
    assert not any(family(replay(9,o)) in known or history_key(9,o) in prefixes for o in chosen)
