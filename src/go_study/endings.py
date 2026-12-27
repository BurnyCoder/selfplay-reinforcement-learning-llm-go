"""Check a symmetric, terminal-only change to previously played games.

A second pass ends the game. Both competitors use exactly the same intervention,
so every changed continuation has a known score. See reports/reviews/28-endings.md.
"""
from .go import State, verify_replay


def intervention(size, game):
    """Return the index of the first immediately winning pass and the resulting points."""
    state = State(size)
    side, history = game["color"], game["moves"]
    first = None
    if side not in (1, -1):
        raise ValueError("Invalid color")
    for ply, move in enumerate(history):
        if (first is None and ply and history[ply-1] == state.pass_move
                and state.margin * state.turn > 0):
            # Verify the alternative terminal score with a different board implementation.
            margin = verify_replay(size, history[:ply] + [state.pass_move])
            if margin != state.margin:
                raise ValueError("Inconsistent terminal score after a second pass")
            first = ply, float(state.turn == side)
        state = state.play(move)
    points = (1 + state.winner * side) / 2
    if points != game["points"] or state.margin != game.get("margin", state.margin):
        raise ValueError("Inconsistent observed result")
    return first or (None, points)


def summarize(record):
    """Keep the original results intact and save the exact ply of each score reversal."""
    modes = {}
    for g in record["games"]:
        r = modes.setdefault(g["mode"], {"points": 0., "games": 0, "changes": []})
        ply, points = intervention(record["size"], g)
        r["points"] += points
        r["games"] += 1
        if points != g["points"]:
            r["changes"].append({"opening": g["opening_id"], "color": g["color"], "ply": ply,
                                 "observed": g["points"], "alternative": points})
    return modes


def note(d):
    """Name both conditions and distinguish a simulated ending from an observed win."""
    scores = []
    for mode, name in (("puct", "with search"), ("direct", "in direct play")):
        r = d["endings"][mode]
        scores.append(f"{d['scores'][mode]['points']:g} to {r['points']:g} of {r['games']} {name}")
    return ("If either player always ended the game with a winning second pass at its first opportunity, "
            "trained points would go from " + " and from ".join(scores) +
            ". These are hypothetical endings of the recorded games. Neither player learned this rule.")
