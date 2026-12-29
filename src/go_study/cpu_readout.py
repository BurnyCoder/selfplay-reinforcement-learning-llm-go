"""Re-score the published language opening and three pass examples, without generating text.

The inputs and actor identifiers are public. The exact adapters are local while the
language study is postponed. See reports/reviews/independent-readout.md for scope.
"""
import os

import numpy as np
from scipy.special import softmax

from .records import Journal, read_json, write_json
from .registry import DATA, LOGS, RESULTS, digest
from .verbal import NAME

CHECKS = RESULTS / "checks"


def differences(decision, logits, outcomes, value):
    """Total variation is half the L1 distance. Compare probabilities on legal actions only."""
    saved = decision["text"]
    legal = decision["legal"]
    scores = np.asarray(logits, dtype=float)
    if not np.isfinite(scores).all() or not np.isfinite([*outcomes, value]).all():
        raise ValueError("Nonfinite CPU readout")
    policy = softmax(scores[legal])
    stored = np.asarray(decision["policy"])[legal]
    tv = float(np.abs(policy - stored).sum()/2)
    wdl = float(np.abs(np.asarray(outcomes) - saved["wdl"]).sum()/2)
    error = abs(float(value) - decision["value"])
    return {"policy_tv":tv, "outcome_tv":wdl, "value_error":error,
            "max_logit_error":float(np.abs(scores - saved["logits"]).max()),
            "saved_top":legal[int(stored.argmax())], "cpu_top":legal[int(policy.argmax())],
            "flagged":max(tv, wdl) > .05 or error > .1}


def main():
    """Use only the two digest-matched exports. No training, free decoding, or tree search."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES=-1 before launching Python")
    import torch

    from .az_model import LanguagePlayer, request, specification
    from .go import replay

    opening = read_json(CHECKS / "language-opening.json")
    later = read_json(CHECKS / "language-late-passes.json")
    exports = read_json(CHECKS / f"{NAME}-first.json")["exports"]
    if (opening["run_id"] != NAME or later["run"] != NAME or opening["initial_sha256"] != exports["start"]
            or later["actor"] != exports["first"] or len(later["cases"]) != 3):
        raise ValueError("Changed case set or actor")
    results = []
    with Journal("cpu-readout", LOGS / "independent") as log:
        actor = LanguagePlayer(specification(), log, device="cpu")
        for stage, cases in (("start", [opening]), ("first", later["cases"])):
            file = DATA / "runs" / NAME / "exports" / f"{stage}.safetensors"
            if digest(file) != exports[stage]:
                raise ValueError("Adapter digest mismatch")
            actor.reload(file)
            for case in cases:
                d = case["decision"]
                prompt = request(d)
                state = replay(actor.size, case.get("moves", [])[:-1])
                if (prompt["prompt"] != actor.codec.prefix(state)
                        or np.flatnonzero(state.legal).tolist() != d["legal"]):
                    raise ValueError("Prompt or legal moves differ from the recorded board")
                with torch.inference_mode():
                    logits, value = actor(*actor.inputs([prompt]))
                scores = logits[0].float().tolist()
                wdl = actor.latest_wdl[0].float().tolist()
                row = dict(stage=stage, game=case["game"], ply=len(state.moves)+1,
                           **differences(d, scores, wdl, value.item()))
                log.emit("prediction", **row, **prompt, logits=scores, outcomes=wdl, value=value.item())
                results.append(row)
        if torch.cuda.is_initialized():
            raise RuntimeError("Unexpected CUDA context")
    write_json(CHECKS / "cpu-readout.json", {"torch":str(torch.__version__), "exports":exports,
                                             "cases":results})


if __name__ == "__main__":
    main()
