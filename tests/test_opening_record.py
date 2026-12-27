"""Check the first publicly displayed turn from raw model outputs alone."""
from copy import deepcopy

import pytest

from go_study import az_opening
from go_study.az_model import specification
from go_study.az_tokens import Codec
from go_study.go import State
from go_study.records import read_json


def test_replay_opening_from_output_tokens_including_both_natural_endings():
    spec,codec = specification(),Codec()
    # Strong pass priors with winning values for Black's first move still need the root noise.
    fake = {}
    def actor(states):
        for state in states:
            prompt = codec.prefix(state)
            r = " Shape matters.\n\n</pre> <b>position</b>."
            fake[prompt] = {"prompt":prompt,"reason":r,"tokens":codec.ids(r)+[codec.ends[0]],
                            "stop":"eos","wdl":[.2,.6,.2],"value":0.,"logits":[0.]*82}
        return az_opening.predict(fake,codec,states)
    choices = az_opening.reconstruct(spec,actor)
    row = az_opening.display(choices[0])
    assert sum(row["visits"])==spec.trials and len(choices)==spec.parallel
    markup = az_opening.markdown(row)
    assert "&lt;b&gt;" in markup and "</pre> <b>" not in markup
    assert row["length"]==len(row["tokens"])-1 and "strength" in row["summary"]
    broken = deepcopy(fake)
    broken[codec.prefix(State(9))]["tokens"].pop()
    with pytest.raises(ValueError):
        az_opening.predict(broken,codec,[State(9)])


def test_published_opening_rejects_changed_visits_and_false_values():
    if not az_opening.FILE.is_file():
        return
    raw = read_json(az_opening.FILE)
    x = az_opening.verify(raw)
    assert x["length"]>0
    for field in ("visits","value"):
        changed = deepcopy(raw)
        changed["decision"][field] = [0]*82 if field=="visits" else -100.
        with pytest.raises(ValueError):
            az_opening.verify(changed)

def test_report_distinguishes_visit_ties_and_prose_from_the_played_move():
    if not az_opening.FILE.is_file():
        return
    row = az_opening.verify(read_json(az_opening.FILE))
    assert "existing" in row["check"] and "81" in row["check"]
    assert row["distinct"]==row["ties"]==sum(row["visits"])
    assert row["move"] in az_opening.highlighted(row)
    assert 81 in az_opening.highlighted(row)
    assert row["negative"]==row["distinct"] and all(q<=0 for q in row["q"])
    assert row["unique"]==len(read_json(az_opening.FILE)["predictions"])
    assert row["token"]==" gi" and row["action"]=="G1"
    assert row["summary"] in az_opening.markdown(row)
    assert az_opening.figure(row).size==(1440,660)
