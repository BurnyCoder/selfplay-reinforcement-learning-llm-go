"""Tiny scripted actor. Test search, training data and recovery before using the GPU."""
from dataclasses import replace

import numpy as np
import pytest

from go_study.az_model import request, specification, verify_decision
from go_study.az_tokens import Codec, point
from go_study.go import State
from go_study.records import read_json, read_lines
from go_study.rollout import samples
from go_study.scripted import Quiet, Scripted
from go_study.training import Runner, Workspace


class Words(Scripted):
    """Output a different phrase for roots and leaves. Only root phrases may enter training."""

    def __init__(self):
        self.codec = Codec()

    def predict(self, states):
        x, v = super().predict(states)
        traces = []
        for state,row in zip(states,x,strict=True):
            reason = " Build a group." if state.turn==1 else " Secure the corner."
            traces.append({"prompt":self.codec.prefix(state),"reason":reason,
                           "tokens":self.codec.ids(reason)+[self.codec.tok.eos_token_id],"stop":"eos",
                           "wdl":[.25,.5,.25],"logits":row.tolist()})
        return x, v, traces

    def update(self, examples, optimizer, micro):
        for ex in examples:
            query = ex["prompt"]
            assert "Reason:" in query["prompt"]
            assert self.codec.validate(query["tokens"])=="eos"
        return super().update(examples,optimizer,micro)


def test_train_both_colors_with_search_and_restore(tmp_path):
    actor = Words()
    spec = specification()
    assert spec.job.search=="alphazero" and spec.job.output=="language"
    assert spec.job.block_one=="pure" and spec.job.update=="lora" and spec.job.start=="post"
    with pytest.raises(ValueError):
        replace(spec,job=replace(spec.job,search="direct"))
    test = replace(spec,volume=64,parallel=8)
    space = Workspace(tmp_path/"raw",tmp_path/"work")
    runner = Runner(test,actor,Quiet(),space)

    def interrupt(stage):
        if stage=="update":
            runner.save()
            raise InterruptedError

    runner.hook = interrupt
    with pytest.raises(InterruptedError):
        runner.run()
    out = Runner(test,Words(),Quiet(),space).run()
    assert out["updates"]>=2 and out["reset_count"]==1
    assert space.weights("first").exists() and space.weights("final").exists()
    for b in (1,2):
        games = list(read_lines(space.games(b)))
        ids = read_json(space.selected(b))
        from go_study.az_replay import pool

        assert len(samples(pool(space.raw,b),ids,"pure"))==len(ids)
        for g in games:
            s = State(9)
            assert g["actor_block"]==b-1
            for m,d in zip(g["moves"],g["decisions"],strict=True):
                verify_decision(actor.codec,s,d,m,16)
                assert d["text"]["move"]==" "+point(m)
                assert request(d)=={"prompt":actor.codec.prefix(s),"tokens":d["text"]["tokens"]}
                assert d["text"]["reason"]==(" Build a group." if s.turn==1 else " Secure the corner.")
                assert d["visits"][m]>0 and sum(d["visits"])==16
                np.testing.assert_array_equal(np.array(d["visits"])/16,d["target"])
                for key,bad in (("wdl",[0.,0.,1.]),("move"," resign"),("prompt","future score")):
                    with pytest.raises(ValueError):
                        verify_decision(actor.codec,s,{**d,"text":{**d["text"],key:bad}},m,16)
                s=s.play(m)
        g=games[0]
        g["decisions"][0]["visits"][g["moves"][0]]=0
        with pytest.raises(ValueError):
            samples(games,[g["id"]+"/0"],"pure")

def test_scripted_evaluation_replays_with_the_same_superko_masks(tmp_path):
    """Run the primary comparison through the actual evaluator, audit and resume paths."""
    from go_study.az_match import matches, played

    spec = specification()
    space = Workspace(tmp_path/"data",tmp_path/"work")
    players = {name:Words() for name in ("start","final")}
    Runner(spec,players["final"],Quiet(),space).run()
    weights = {"start":"a","final":"b"}
    panels = matches(spec,space,Quiet(),players,weights)
    assert panels["primary"]["scores"]["games"]==32
    assert panels["uniform-start"]["scores"]["games"]==16
    assert panels["uniform-final"]["scores"]["games"]==16
    for key,panel in panels.items():
        assert played(spec,space.raw,key,players["start"].codec)==panel
    assert matches(spec,space,Quiet(),players,weights)==panels
    with pytest.raises(ValueError):
        matches(spec,space,Quiet(),players,{"start":"a","final":"c"})
