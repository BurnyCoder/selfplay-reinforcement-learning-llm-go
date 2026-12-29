"""Recompute the unfinished language player's first block from local games and logged predictions.

Run `uv run --no-sync python -m go_study.independent_loss`. No model, optimizer or device monitor.
The public first-block record identifies the evidence. The private journal supplies pre-update scores.
"""
import json
import math
from collections import Counter
from statistics import mean

import numpy as np

from .go import State, verify_replay
from .records import read_json, read_lines
from .registry import DESIGN, LOCAL, LOGS, RESULTS, digest, stable_seed
from .verbal import CFG, NAME


def positions(block):
    """Rebuild legal masks, visit targets and mover labels before drawing the sample."""
    folder = LOCAL / NAME / "blocks"
    games, selected = folder / "01.jsonl.zst", folder / "01.selection.json"
    if digest(games) != block["raw_sha256"] or digest(selected) != block["selection_sha256"]:
        raise ValueError("Block or selection digest mismatch")
    rows = {}
    for game in read_lines(games):
        state = State(CFG["size"])
        margin = verify_replay(state.size, game["moves"])
        winner = (margin > 0) - (margin < 0)
        if margin != game["margin"] or winner != game["winner"] or game["actor_block"] != 0:
            raise ValueError("Wrong result or actor")
        for ply, (move, d) in enumerate(zip(game["moves"], game["decisions"], strict=True)):
            legal = np.flatnonzero(state.legal).tolist()
            counts = d["visits"]
            if (d["legal"] != legal or len(counts) != len(state.legal) or sum(counts) != CFG["trials"]
                    or any(type(n) is not int or n < 0 or (n and i not in legal) for i, n in enumerate(counts))
                    or d["target"] != [n / CFG["trials"] for n in counts] or not counts[move]):
                raise ValueError("Wrong legal actions or visit target")
            rows[f"{game['id']}/{ply}"] = d, (-1)**ply * winner
            state = state.play(move)
    order = read_json(selected)
    # Draw independently from the flat list in archived order, including repeated positions.
    rng = np.random.default_rng(stable_seed(DESIGN["development"][1], "language-replay", 1))
    keys = list(rows)
    expected = [keys[i] for i in rng.integers(len(keys), size=block["examples"])]
    if len(rows) != block["positions"] or order != expected:
        raise ValueError("Different replay order")
    return rows, order


def score(d, z, logits, value):
    """Scalar log-sum-exp for the data terms in https://arxiv.org/pdf/1712.01815#page=3 ."""
    legal, target = d["legal"], d["target"]
    if len(logits) != len(target) or not all(map(math.isfinite, logits)) or not -1 <= value <= 1:
        raise ValueError("Invalid training prediction")
    best = max(legal, key=logits.__getitem__)
    log_z = logits[best] + math.log(math.fsum(math.exp(logits[i] - logits[best]) for i in legal))
    ce = math.fsum(target[i] * (log_z - logits[i]) for i in legal)
    mse = (value - z)**2
    # torch.argmax takes the first maximum. A different tied move counts as disagreement.
    return {"policy": ce, "value_mse": mse, "loss": ce + mse, "top1": int(best == target.index(max(target)))}


def verify():
    """Require every microbatch and optimizer boundary to match the first-block record."""
    archive = read_json(RESULTS / "checks" / f"{NAME}-first.json")
    training = archive["training"]
    block, = training["blocks"]
    rows, order = positions(block)
    # The retained updates are all in this segment, before the second block's interrupted sessions.
    journal = LOGS / NAME / "2026-12-27T13-39-03.486Z-1798378743486955600-00001.jsonl.zst"
    errors, labels = Counter(), Counter()
    seen, batch = [], []
    steps = micro = ties = 0
    for event in read_lines(journal):
        if event["event"] == "block":
            break
        if event["event"] == "train_batch":
            expected = archive["microbatches"][micro]
            micro += 1
            if event["at"] != expected["at"] or event["examples"] != expected["examples"]:
                raise ValueError("Unexpected microbatch")
            columns = (event[k] for k in ("examples", "prompts", "logits", "values"))
            for key, prompt, logits, value in zip(*columns, strict=True):
                d, z = rows[key]
                if key != order[len(seen)] or prompt != {k: d["text"][k] for k in ("prompt", "tokens")}:
                    raise ValueError("Wrong example, prompt or explanation")
                seen.append(key)
                labels[z] += 1
                ties += d["visits"].count(max(d["visits"])) > 1
                batch.append(score(d, z, logits, value))
        elif event["event"] == "update":
            metrics = training["metrics"][steps]
            steps += 1
            if (len(batch) != DESIGN["training"]["batch"] or event["step"] != steps
                    or event["examples"] != len(seen) or any(event[k] != v for k, v in metrics.items())):
                raise ValueError("Wrong update boundary or recorded metrics")
            for key in batch[0]:
                error = abs(mean(row[key] for row in batch) - metrics[key])
                if not math.isfinite(error) or error > (0 if key == "top1" else 1e-5):
                    raise ValueError(f"Step {steps} disagrees on {key} by {error}")
                errors[key] = max(error, errors[key])
            batch.clear()
    else:
        raise ValueError("Missing end of the first training block")
    if (batch or seen != order or micro != len(archive["microbatches"]) or training["run_id"] != NAME
            or len(seen) != training["examples"] or event["block"] != block["block"] or block["block"] != 1
            or steps != training["updates"] or steps != len(training["metrics"])):
        raise ValueError("Incomplete first-block evidence")
    for key in ("policy", "value_mse", "loss"):
        if not math.isclose(errors[key], archive["losses"]["maximum_error"][key], abs_tol=1e-12):
            raise ValueError(f"Different maximum discrepancy for {key}")
    return {"run": NAME, "steps": steps, "examples": len(seen), "distinct": len(set(seen)),
            "tied_targets": ties, "mover_results": labels, "maximum_error": errors}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
