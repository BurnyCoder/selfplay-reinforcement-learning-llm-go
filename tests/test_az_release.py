"""Integrations for public replay, identity and variable-volume training."""
from dataclasses import asdict

import numpy as np
import pytest

from go_study.az_model import specification
from go_study.az_tokens import Codec
from go_study.progress import snapshot, status_text
from go_study.public_player import compare_probe, repository
from go_study.verbal import CFG, NAME


def test_language_family_and_export_fields():
    job = asdict(specification().job)
    assert repository(job)==CFG["model"]
    with pytest.raises(ValueError):
        repository({**job,"run_id":"study-unknown"})
    codec = Codec()
    assert codec.mapping()[40]=={"action":40,"point":"E5","code":" ee","token_id":codec.moves[40]}
    item = {"prompts":["a"],"search_moves":[3],"visits":[[0,1]],"logits":[[1.,2.]],"values":[.25],
            "reasons":[" Hold this corner."],"wdl":[[.4,.45,.15]]}
    compare_probe(item,item.copy())
    for bad in [{"reasons":[" Empty."]},{"wdl":np.array([[.4,.46,.14]])}]:
        with pytest.raises(ValueError):
            compare_probe(item,{**item,**bad})


def test_live_budget_is_a_minimum_for_language_selfplay():
    row = snapshot({"starting":{"phase":"training","settings":asdict(specification())},
                    "at":"2026-12-27T09:00:00Z","run_id":NAME,
                    "resources":{"elapsed_s":12.5},"checkpoint":{"block":2,"updates":20},
                    "collected":{"block":2,"positions":1025}})
    assert row["updates"]==20 and row["examples"]==1280 and "target_updates" not in row
    assert "minimum" in status_text(row) and "1,280" in status_text(row)
