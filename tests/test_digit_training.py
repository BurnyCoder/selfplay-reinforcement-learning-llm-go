"""Two-block scripted self-play with real search, actual digit parsing and temporary exports."""
from dataclasses import asdict, replace
from hashlib import sha256

import numpy as np

from go_study import az_report
from go_study.az_model import codec_for, specification
from go_study.az_run import inspect_training
from go_study.records import write_json
from go_study.scripted import Quiet, Scripted
from go_study.training import Runner, Workspace
from go_study.verbal import DIGIT_RUN


class Digits(Scripted):
    """The reason, ratings and counters are fixtures. The Go game and search are real."""

    def __init__(self):
        self.codec = c = codec_for(DIGIT_RUN)
        digits = np.eye(9)[[0]*81+[8,4]].tolist()
        self.output = c.emit(digits)
        self.logits,self.value = c.parse(self.output)

    def predict(self,states):
        c = self.codec
        reason = " Consider passing."
        text = [{"prompt":c.prefix(s),"tokens":c.ids(reason)+[c.ends[0]],"reason":reason,
                 "stop":"eos","logits":self.logits,**self.output} for s in states]
        return np.tile(self.logits,(len(states),1)),np.full(len(states),self.value),text


def test_numeric_training_exports_initial_intermediate_and_final(tmp_path,monkeypatch):
    monkeypatch.setattr(az_report,"RESULT",tmp_path/"probability.json")
    start = sha256(b"scripted 0").hexdigest()
    write_json(az_report.RESULT,{"evaluation":{"complete":True},"reload":{"exports":{"start":start}}})
    spec = replace(specification(DIGIT_RUN),volume=64,parallel=4)
    actor = Digits()
    space = Workspace(tmp_path/"data",tmp_path/"state")
    write_json(space.raw/"config.json",asdict(spec))
    stats = Runner(spec,actor,Quiet(),space).run()
    blocks = inspect_training(spec,space.raw,actor.codec,stats)["blocks"]
    for b in blocks:
        assert b["ratings"]["values"][4]==b["positions"]
        assert 0<b["distinct_examples"]<=b["examples"]
        assert -1<=b["mean_reward"]<=1
        assert b["visits"]==b["positions"]*spec.trials
    weights = [space.weights(k).read_bytes() for k in ("start","first","final")]
    assert len(set(weights))==3 and sha256(weights[0]).hexdigest()==start
