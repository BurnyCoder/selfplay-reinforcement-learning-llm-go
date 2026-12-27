"""Replay only recorded self-play responses. No inference and no changes to search."""
from copy import deepcopy

import pytest

from go_study.actor_batches import Audit, extract, replay_block
from go_study.go import State
from go_study.records import write_lines
from go_study.rollout import new_games, play_batch
from go_study.training import Spec
from go_study.value_check import PILOT


def packet(states,top,value=0.,gap=185):
    """Make an observation with an independently specified best score."""
    scores = [0.]*(states[0].pass_move+1)
    scores[top] = 32.
    return {"prompts":[s.prompt for s in states],"logits":[scores]*len(states),
            "values":[value]*len(states),"gap_ms":gap}


def test_current_legal_mask_and_fresh_reference_per_count():
    """An illegal high score cannot win, even if the raw argmax changes."""
    s = State(7).play(0)
    first = packet([s],1)
    first["logits"][0][0] = 36.
    frames = [first,packet([s,s],1,.125),packet([s],2),packet([s,s],1,.125)]
    a = Audit(iter(frames))
    for group in ([s],[s,s],[s],[s,s]):
        a.predict(group)
    counts = a.counts
    assert (counts["inputs"],counts["repeat"],counts["changed"])==(6,5,5)
    assert (counts["same_size"],counts["same_changed"])==(4,1)
    assert (counts["top_changed"],counts["disjoint"])==(1,1)
    assert counts["value_max"]==.125 and counts["logit_max"]==36.
    assert counts["calls"]==4 and counts["whole_repeats"]==1


def test_ties_are_distinct_from_disjoint_greedy_choices():
    """Moving from {A1,B1} to {B1} changes the set but need not change a tied choice."""
    s = State(7)
    a = packet([s],0)
    a["logits"][0][1] = 32.
    audit = Audit(iter([a,packet([s],1)]))
    audit.predict([s])
    audit.predict([s])
    assert audit.counts["top_changed"]==1 and audit.counts["disjoint"]==0


@pytest.mark.parametrize("bad",[{"prompts":["another board"]},{"values":[float("nan")]},
    {"logits":[[0.]]},{"values":[1.25]},{"gap_ms":-2},{"private":"unrelated"}])
def test_reject_bad_frames(bad):
    s = State(7)
    with pytest.raises(ValueError):
        Audit(iter([packet([s],0)|bad])).predict([s])


def test_extraction_drops_metadata_and_does_not_time_across_moves(tmp_path):
    """Keep adjacent prediction intervals only. Stop at the requested block boundary."""
    frame = packet([State(7)],1)
    frame.pop("gap_ms")
    events = ["prediction","prediction","move","prediction","block","prediction"]
    write_lines(tmp_path/"test.jsonl.zst",
                (dict(frame,event=e,role="actor",at=f"2026-12-27T00:00:00.{i}00Z",private="omit")
                 for i,e in enumerate(events)))
    assert list(extract(tmp_path,1))==[frame|{"gap_ms":gap} for gap in (None,100,None)]


def test_reconstruct_real_search_and_reject_wrong_trace():
    """The verifier must check the actual visits and move, not just totals."""
    spec = Spec(PILOT,7,64,parallel=2)
    games = new_games(spec,1,0)
    frames = []

    def observation(states):
        row = packet(states,49)
        frames.append(row)
        return row["logits"],row["values"]

    class Quiet:
        def emit(self,*args,**kwargs):
            pass

    play_batch(games,spec,1,observation,Quiet(),lambda _:None)
    a = Audit(iter(frames))
    replay_block(spec,1,games,a)
    assert a.counts["inputs"]==sum(len(f["values"]) for f in frames)
    bad = deepcopy(games)
    bad[0]["decisions"][0]["visits"][0] += 1
    with pytest.raises(ValueError,match="replay"):
        replay_block(spec,1,bad,Audit(iter(frames)))
    with pytest.raises(ValueError,match="missing"):
        replay_block(spec,1,games,Audit(iter(frames[:-1])))
