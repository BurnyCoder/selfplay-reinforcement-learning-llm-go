"""Check the evidence boundary between a rolled-back optimizer and its one retained replay."""
import math

import pytest

from go_study.recovery import differences, summarize


def position(key):
    """The third move has a high logit but is illegal on this artificial two-choice board."""
    return {"id": key, "prompt": "same position", "legal": [True, True, False],
            "target": [1., 0., 0.], "outcome": 1}


def step(i, prediction, value):
    """Two legal actions let us check loss changes with a scalar log-sum-exp."""
    ce = math.log1p(math.exp(-prediction))
    mse = (value-1)**2
    return {"step": i, "examples": [str(i)], "prompts": ["same position"],
            "logits": [[prediction, 0., 123.]], "values": [value],
            "metrics": {"policy": ce, "value_mse": mse, "loss": ce+mse, "grad_norm": 1.}}


def test_replay_evidence_preserves_differences():
    """A changed prediction may affect only a value or flip an actual legal move."""
    original = [step(3, 0.5, 0.1), step(4, 1., 0.25)]
    retained = [step(3, 0.5, 0.1), step(4, -1., 0.5)]
    retained[0]["metrics"]["grad_norm"] += 1e-5
    info = summarize([position("3"), position("4")], original, retained, 2, 1)
    assert info["updates"] == info["examples"] == 2
    assert info["peak"]["logit"] == 2 and info["peak"]["value"] == .25
    assert info["identical_outputs"] == 1 and info["identical_updates"] == 0
    assert info["changed_moves"] == 1
    assert info["steps"][0]["grad_norm"] == pytest.approx(1e-5)
    assert info["steps"][1]["loss"] == pytest.approx(1+.25-.75**2)


def test_refuse_changed_data_or_lost_updates():
    """Fields must still match the immutable board, labels and optimizer cursor."""
    batch = [position("3")]
    entry = step(3, 0.5, 0.1)
    for wrong in ({"prompts":["another"]}, {"examples":["4"]}, {"values":[0.9]}):
        with pytest.raises(ValueError):
            differences(batch, entry, {**entry, **wrong})
    for other in ([], [step(4, 0.5, 0.1)], [entry, entry]):
        with pytest.raises(ValueError):
            summarize(batch, [entry], other, 2, 1)
