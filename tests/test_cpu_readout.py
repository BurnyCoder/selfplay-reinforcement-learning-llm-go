"""Use artificial probabilities to check the CPU readout comparison without a decoder."""
import numpy as np
import pytest

from go_study.cpu_readout import differences


def test_distribution_errors_ignore_illegal_moves_but_raw_logit_check_keeps_them():
    decision = {"legal":[0, 2], "policy":[.25, 0, .75], "value":.25,
                "text":{"logits":[0, 5, np.log(3)], "wdl":[.5, .25, .25]}}
    row = differences(decision, [0, 8, 0], [.25, .25, .5], -.25)
    assert row["policy_tv"] == pytest.approx(.25)
    assert row["outcome_tv"] == pytest.approx(.25)
    assert row["value_error"] == pytest.approx(.5)
    assert row["max_logit_error"] == pytest.approx(3.)
    assert row["flagged"]
    with pytest.raises(ValueError):
        differences(decision, [0, 0, np.nan], [.25, .25, .5], -.25)
