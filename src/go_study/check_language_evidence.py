"""Recount the postponed experiment without starting a player or changing any files.

The default needs only public JSON. --local additionally reads the maintainer's
original games, console captures, journals and checkpoint metadata. No model is built.
"""
import argparse
import json
import os
from collections import Counter
from statistics import median

import numpy as np
import zstandard
from scipy.special import log_softmax

from .go import State, replay, verify_replay
from .openings import bank, family, history_key
from .records import read_json, read_lines
from .registry import DATA, DESIGN, LOCAL, LOGS, RESULTS, ROOT, digest, stable_seed
from .verbal import CFG, NAME, NUMBERS, SOLVER


def check(condition, message):
    """Keep checks active even when Python runs with optimization."""
    if not condition:
        raise ValueError(message)


def evidence(name):
    return read_json(RESULTS / "checks" / f"{name}.json")


def public(first, hold):
    """Use game lengths and individual records independently of the web and report tables."""
    rows = hold["games"]
    totals = hold["latest"]
    finished = [g["ply"] for g in rows if g["finished"]]
    open_ply, = [g["ply"] for g in rows if not g["finished"]]
    check(len(rows) == len({g["id"] for g in rows}) == totals["games"], "Game IDs")
    check(len(finished) == totals["complete"] and sum(finished) == totals["usable"], "Finished games")
    check(sum(finished) + open_ply == totals["decisions"], "Retained game lengths")
    check(all(g["simulations"] == CFG["trials"] * g["ply"] for g in rows)
          and sum(g["simulations"] for g in rows) == totals["simulations"], "Search budgets")
    draws = [key for batch in first["microbatches"] for key in batch["examples"]]
    check(len(draws) == hold["examples"] and first["training"]["updates"] == hold["updates"], "Updates")
    block = first["observed"]["blocks"][0]
    check(len(set(draws)) == block["distinct_examples"] and len(draws) == block["examples"], "Draw counts")
    margins = []
    for row in evidence("language-late-passes")["cases"]:
        # A second pass leaves the stones unchanged. Use sgfmill to score the resulting board.
        moves = row["moves"]
        check(moves[-2] == 81, "No preceding pass")
        margins.append((-1)**(len(moves)-1) * verify_replay(9, moves[:-1] + [81]))
    cap = evidence("language-cap")
    stops = Counter(d["text"]["stop"] for g in cap["games"] for d in g["decisions"])
    return {"block_two": totals, "retained_ply": open_ply, "updates": hold["updates"], "draws": len(draws),
            "distinct": len(set(draws)), "pass_margins": margins, "retired_run_stops": stops}


def journals(hold):
    """Compare full decoded streams. Buffered line reads can hide the tail of an open zstd frame.

    https://python-zstandard.readthedocs.io/en/latest/decompressor.html
    """
    chunks = iter(sorted((LOGS / NAME).glob("*.jsonl.zst")))
    batches, replies, events, tails = [], {}, [], []
    for console in sorted((ROOT / ".runtime").glob("az-plain-*.log")):
        count = 0
        with console.open("rb") as copy:
            while copy.peek(1):
                with next(chunks).open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as stream:
                    data = stream.read()
                lines = data.count(b"\n")
                count += lines
                # The Windows console uses CRLF. Each compact journal row has exactly one LF.
                check(copy.read(len(data)+lines).replace(b"\r\n", b"\n") == data, "Console differs")
                for line in data.splitlines():
                    if b'"event":"train_batch"' in line[:100]:
                        batches.append(json.loads(line))
                    elif not batches and b'"event":"prediction"' in line[:100]:
                        event = json.loads(line)
                        for prompt, tokens in zip(event["prompts"], event["tokens"], strict=True):
                            check(replies.setdefault(prompt, tokens) == tokens, "Changed first-block reply")
                    elif b'"event":"move"' in line[:100]:
                        event = json.loads(line)
                        if event["at"] > hold["latest"]["at"]:
                            tails.append({k: event[k] for k in ("ply", "at", "sequence")})
        events.append(count)
    check(next(chunks, None) is None and tails == hold["uncommitted"], "Journal boundaries")
    lengths = [len(tokens)-1 for tokens in replies.values()]
    return batches, {"journal_rows": events, "prompts": len(lengths), "tokens": sum(lengths),
                     "median": median(lengths), "longest": max(lengths)}


def retained(hold, first):
    """Check both local digests. Read only the trusted current checkpoint with tensors on meta.

    https://docs.pytorch.org/docs/stable/meta.html
    """
    check(os.getenv("CUDA_VISIBLE_DEVICES") == "-1", "Set CUDA_VISIBLE_DEVICES=-1 first")
    import torch

    root = DATA / "runs" / NAME
    folder = root / "recovery"
    slots = read_json(folder / "latest.json")["slots"]
    check({s["file"] for s in slots} == {"a.pt", "b.pt"} and len(slots) == 2, "Recovery files")
    for slot in slots:
        check(digest(folder / slot["file"]) == slot["sha256"], "Slot integrity")
    check(slots[0]["sha256"] == hold["latest"]["sha256"], "Receipt digest")
    for stage, expected in first["exports"].items():
        check(digest(root / "exports" / f"{stage}.safetensors") == expected, "Export digest")
    saved = torch.load(folder / slots[0]["file"], map_location="meta", weights_only=True)
    progress = saved["progress"]
    check(saved["journal_sequence"] == hold["sequence"] and progress["metrics"] == first["training"]["metrics"]
          and progress["phase"] == "collect" and progress["block"] == hold["block"], "Training cursor")
    games = progress["games"] + progress["active"]
    for game, row in zip(games, hold["games"], strict=True):
        check(game["id"] == row["id"] and len(game["moves"]) == row["ply"]
              and ("winner" in game) == row["finished"], "Checkpoint game")
    for row in evidence("language-late-passes")["cases"]:
        game = games[row["index"]]
        n = len(row["moves"])
        check(game["moves"][:n] == row["moves"] and game["decisions"][n-1] == row["decision"], "Pass case")
    return games


def roots(games, openings):
    """Reconstruct only earlier boards at each turn, then compare the prompt, visits and legal policy."""
    from .az_tokens import question

    rows = {}
    for game in games:
        state = State(9)
        moves = game["moves"]
        ended = moves[-2:] == [81, 81]
        margin = verify_replay(9, moves, require_terminal=ended)
        if ended:
            check(margin == game["margin"] and np.sign(margin) == game["winner"], "Game result")
        for i, (move, d) in enumerate(zip(moves, game["decisions"], strict=True)):
            key = f"{game['id']}/{i}"
            text = d["text"]
            expected = (f"<|im_start|>user\n{question(state)}<|im_end|>\n"
                        "<|im_start|>assistant\n<think>\n\n</think>\n\nReason:")
            check(text["prompt"] == expected and text["stop"] == "eos", f"Pre-move question {key}")
            visits = np.array(d["visits"])
            legal = np.flatnonzero(state.legal)
            check(legal.tolist() == d["legal"] and visits.sum() == CFG["trials"] and visits[move] > 0
                  and not visits[~state.legal].any() and np.array_equal(visits/visits.sum(), d["target"]), key)
            if i >= CFG["sampling_moves"]:
                check(visits[move] == visits.max(), key)
            p = np.zeros(82)
            p[legal] = np.exp(log_softmax(np.array(text["logits"])[legal]))
            np.testing.assert_allclose(p, d["policy"], rtol=1e-10)
            check(abs(text["wdl"][0]-text["wdl"][2]-d["value"]) < 1e-7, key)
            rows[key] = d, state.turn * game["winner"] if ended else None, family(state) in openings
            state = state.play(move)
    return rows


def losses(rows, order, batches, first):
    """Recompute the supervised terms of Silver et al., Eq. 1, using every draw in order."""
    values = []
    for batch in batches:
        for key, prompt, logits, value in zip(*(batch[k] for k in ("examples", "prompts", "logits", "values")),
                                              strict=True):
            d, z, _ = rows[key]
            check(order[len(values)] == key and prompt == {k: d["text"][k] for k in ("prompt", "tokens")}, key)
            legal = d["legal"]
            ce = -np.dot(np.array(d["target"])[legal], log_softmax(np.array(logits)[legal]))
            values.append([ce, (value-z)**2, ce+(value-z)**2])
    means = np.array(values).reshape(-1, DESIGN["training"]["batch"], 3).mean(axis=1)
    logged = [[r[k] for k in ("policy", "value_mse", "loss")] for r in first["training"]["metrics"]]
    np.testing.assert_allclose(means, logged, rtol=0, atol=1e-6)
    return float(np.max(np.abs(means-logged)))


def local(first, hold):
    """Compare both saved blocks with planned language openings without producing any new outcomes."""
    folder = LOCAL / NAME
    raw, selection = folder / "blocks/01.jsonl.zst", folder / "blocks/01.selection.json"
    info = first["training"]["blocks"][0]
    check(digest(raw) == info["raw_sha256"] and digest(selection) == info["selection_sha256"], "First block")
    games = list(read_lines(raw))
    partial = retained(hold, first)
    banks = bank(9, tuple(item["opening_seed"] for item in (CFG, NUMBERS, SOLVER)))
    families = [family(replay(9, h)) for panel in banks for h in panel]
    check(len(set(families)) == len(families), "Overlapping opening families")
    width = 2*CFG["pairs_per_length"] + CFG["uniform_pairs_per_length"]
    planned = [h for i, h in enumerate(banks[2]) if i % DESIGN["evaluation"]["per_length"] < width]
    openings = {family(replay(9, h)) for h in planned}
    # Short matching prefixes are possible even when all planned endpoints are disjoint.
    prefixes = {history_key(9, h[:k]) for h in planned for k in range(1, len(h)+1)}
    longest = max((k for g in games+partial for k in range(1, min(len(g["moves"]), max(map(len, planned)))+1)
                   if history_key(9, g["moves"][:k]) in prefixes), default=0)
    rows = roots(games, openings)
    second = roots(partial, openings)
    order = read_json(selection)
    seed = read_json(folder / "config.json")["job"]["seed"]
    rng = np.random.default_rng(stable_seed(seed, "language-replay", 1))
    check(rng.choice(list(rows), len(order)).tolist() == order, "Draw order")
    errors = [[(d["value"]-z)**2, (np.average(d["q"], weights=d["visits"])-z)**2, z*z]
              for d, z, _ in rows.values()]
    batches, counts = journals(hold)
    tree = first["tree_replay"]["1"]
    check((counts["prompts"], counts["tokens"], counts["median"], counts["longest"])
          == (tree["inputs"], tree["length_sum"], tree["median_length"], tree["maximum_length"]), "Lengths")
    block = first["observed"]["blocks"][0]
    check(len(rows) == block["positions"] and len(second) == hold["latest"]["decisions"], "Turns")
    mse = np.mean(errors, axis=0)
    np.testing.assert_allclose(mse, [block[k] for k in ("network_error", "search_error", "zero_error")],
                               rtol=0, atol=1e-12)
    return dict(**counts, turns=[len(rows), len(second)], first_mse=mse.tolist(), longest_shared_prefix=longest,
                training_loss_error=losses(rows, order, batches, first), opening_families=len(openings),
                matching_roots=sum(hit for _, _, hit in (*rows.values(), *second.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="also check the original maintainer files")
    args = parser.parse_args()
    initial, pause = evidence(NAME + "-first"), evidence("language-postponed")
    print(json.dumps(public(initial, pause), indent=2))
    if args.local:
        print(json.dumps(local(initial, pause), indent=2))
