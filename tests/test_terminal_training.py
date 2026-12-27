"""Verify the conditional fork with a real Go tree and synthetic language predictions only."""
from dataclasses import asdict, replace

import numpy as np
import pytest
from test_az_trace import Capture, Words

from go_study import audit, az_depth, az_report, az_shared, az_trace
from go_study.az_model import specification
from go_study.az_replay import pool
from go_study.az_run import inspect_training
from go_study.records import read_json, read_lines, write_json, write_lines
from go_study.registry import digest
from go_study.rollout import samples
from go_study.training import Runner, Workspace
from go_study.verbal import CFG, NAME, TERMINAL_RUN


def test_reuse_before_first_update_only_and_rederive_each_actual_training_target(tmp_path,monkeypatch):
    spec = replace(specification(),blocks=1,volume=64,parallel=8)
    base = Workspace(tmp_path/NAME,tmp_path/"original")
    write_json(base.raw/"config.json",asdict(spec))
    monkeypatch.setattr(az_trace,"LOGS",tmp_path/"logs")
    monkeypatch.setattr(az_depth,"PREFIX",tmp_path/"none")
    monkeypatch.setattr(az_shared,"PROJECTED",tmp_path/"no-preview")
    class Actor(Words):
        """Use synthetic network outputs with the production batch logger."""

        def __init__(self):
            super().__init__()
            self.capture = Capture(Words())
            self.observed = []

        def predict(self,states):
            if getattr(self,"fork",False):
                assert self.counter>0, "Never search fresh games until the first block has been learned"
            return self.capture.predict(states)

        def update(self,examples,optimizer,micro):
            self.observed.extend(examples)
            return super().update(examples,optimizer,micro)

    original = Actor()
    stats = Runner(spec,original,original.capture,base).run()
    write_lines(az_trace.LOGS/NAME/"log.jsonl.zst",original.capture.rows)
    source = az_trace.audit_search(base.raw,spec,original.codec,rebuild=True)
    transcript = base.raw/az_trace.TRAIN
    monkeypatch.setattr(az_shared,"LOCAL",tmp_path)
    monkeypatch.setattr(az_report,"RESULT",tmp_path/"original.json")
    def score(n):
        return {"scores":{"wins":0,"losses":n,"draws":0,"games":n}}
    panels = {"primary":score(32),"uniform-start":score(16),"uniform-final":score(16)}
    manifest = {"training":stats,"files":{az_shared.FIRST:digest(base.games(1))},
                "model":{"language":CFG},"reload":{"exports":{"start":digest(base.weights("start"))}},
                "evaluation":{"panels":panels}}
    manifest["files"][az_trace.TRAIN] = digest(transcript)
    manifest.update(tree_replay=source,shared_prefix_sha256=az_shared.search_digest(transcript))
    write_json(az_report.RESULT,manifest)
    fork = replace(specification(TERMINAL_RUN),volume=64,parallel=8)
    space = Workspace(tmp_path/TERMINAL_RUN,tmp_path/"recovery")
    actor = Actor()
    actor.fork = True
    result = Runner(fork,actor,actor.capture,space).run()
    write_lines(az_trace.LOGS/TERMINAL_RUN/"log.jsonl.zst",actor.capture.rows)
    trees = az_trace.audit_search(space.raw,fork,actor.codec,rebuild=True)
    assert trees["1"]==source["1"] and trees==az_trace.audit_search(space.raw,fork,actor.codec)
    sig = az_shared.search_digest(space.raw/az_trace.TRAIN)
    assert sig==manifest["shared_prefix_sha256"]
    assert az_shared.verify_replay(space.raw,trees,sig)["2"]["draws"]==result["blocks"][1]["examples"]
    with pytest.raises(ValueError):
        az_shared.verify_replay(space.raw,trees,"altered")
    assert inspect_training(fork,space.raw,actor.codec,result)["blocks"][0]["positions"]==stats["blocks"][0]["positions"]
    assert space.games(1).read_bytes()==base.games(1).read_bytes()
    assert space.selected(1).read_bytes()!=base.selected(1).read_bytes()
    assert all(g["id"].startswith(TERMINAL_RUN+"/b02/") for g in read_lines(space.games(2)))
    assert digest(space.weights("start"))==digest(base.weights("start"))
    independent = [x for i,b in enumerate(result["blocks"],1) for x in audit.examples(space.raw,i,b)]
    for a,b in zip(actor.observed,independent,strict=True):
        assert a["id"]==b["id"] and a["prompt"]==b["prompt"] and a["outcome"]==b["outcome"]
        np.testing.assert_array_equal(a["target"],b["target"])
        np.testing.assert_array_equal(a["legal"],b["legal"])
    for b in (1,2):
        data = pool(space.raw,b)
        selected = read_json(space.selected(b))
        initial = samples(data,selected,"pure")
        altered = samples(data,selected,"pure",terminal=True)
        for i,j in zip(initial,altered,strict=True):
            assert i["outcome"]==j["outcome"] and i["legal"][-1]
    with pytest.raises(ValueError):
        az_shared.donor("blocks/02.jsonl.zst")
    with pytest.raises(ValueError):
        az_shared.verify_game_block(space.games(2))
    # Even a complete set of comparisons cannot authorize training when both majorities passed.
    panels["primary"]["scores"].update(wins=17,losses=15)
    panels["repeat"]=panels["primary"]
    write_json(az_report.RESULT,manifest)
    with pytest.raises(ValueError):
        az_shared.donor(az_shared.FIRST)


def test_donor_digest_reads_every_answer_but_never_uses_the_second_actor(tmp_path):
    p = tmp_path/"search.jsonl.zst"
    def trace(a,b):
        write_lines(p,[{"key":["1","abc",1],"answers":[{"tokens":[a]}]},
                       {"key":["2","def",1],"answers":[{"tokens":[b]}]}])
        return az_shared.search_digest(p)
    assert trace(3,6)==trace(3,5)!=trace(4,5)
