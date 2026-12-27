"""How often would dropping earlier boards change the legal choices in published self-play?

The comparison leaves current-board repetition, pass and the side to play intact.
See https://tromp.github.io/go.html and reports/reviews/25-chess-history.md.
"""
from dataclasses import replace

from .go import State, coordinate
from .records import read_json, read_lines, write_json
from .registry import LOCAL, RESULTS, digest


def inspect(state, decision):
    """Check the real mask first, then remove only the earlier distinct colorings."""
    if decision["legal"] != list(state.placements):
        raise ValueError("Archived legal mask differs from complete history")
    current = replace(state, seen=frozenset({state.stones}))
    return sorted(current.placements.keys() - state.placements.keys())


def measure(path):
    """Replay once in file order and retain the first difference for inspection."""
    games = positions = affected = actions = 0
    first = None
    for game in read_lines(path):
        state = State(game["size"])
        games += 1
        for a, d in zip(game["moves"], game["decisions"], strict=True):
            blocked = inspect(state, d)
            positions += 1
            if blocked:
                affected += 1
                actions += len(blocked)
                if first is None:
                    first = {"game":game["id"], "ply":len(state.moves)+1, "prompt":state.prompt,
                             "moves":[coordinate(state.size, i) for i in blocked]}
            state = state.play(a)
        if not state.done or state.winner != game["winner"] or state.margin != game["margin"]:
            raise ValueError("Game did not replay to the archived score")
    return {"games":games, "positions":positions, "affected":affected, "actions":actions, "first":first}


def run(name, folder=None):
    """Bind all counts to the original block hashes. An external replay only verifies."""
    record = read_json(RESULTS/"runs"/f"{name}.json")
    rows = []
    for i, block in enumerate(record["training"]["blocks"], 1):
        path = (folder or LOCAL/name)/"blocks"/f"{i:02d}.jsonl.zst"
        if block["source"] != "pure" or block["block"] != i or digest(path) != block["raw_sha256"]:
            raise ValueError("Expected the frozen pure self-play games in order")
        rows.append(dict(block=i, sha256=block["raw_sha256"], **measure(path)))
    totals = {k:sum(r[k] for r in rows) for k in ("games","positions","affected","actions")}
    data = {"run_id":name, "totals":totals, "blocks":rows}
    output = RESULTS/"checks"/f"history-{name}.json"
    if folder is None:
        write_json(output, data)
    elif data != read_json(output):
        raise ValueError("Published repetition counts differ")
    return totals
