"""Trace a learner's own complete games, then recover position labels by rule replay."""
import random

import numpy as np

from .go import State, coordinate, replay, verify_replay
from .registry import stable_seed
from .search import choose


def game_id(job, block, index):
    return f"{job.run_id}/b{block:02d}/g{index:07d}"


def new_games(spec, block, first):
    """All members of a batch share the same frozen actor and own distinct game streams."""
    job = spec.job
    return [{"id": game_id(job, block, i), "size": spec.size, "index": i, "moves": [],
             "decisions": [], "actor_block": block-1, "search": job.search, "source": "pure"}
            for i in range(first, first+spec.parallel)]


def record(choice, state):
    """Persist priors, backed-up values, visits, legal mask and the actual policy separately."""
    extra = {}
    if choice.text is not None:
        from .az_tokens import point

        extra["text"] = {**choice.text, "move":" "+point(choice.move)}
    return {**extra,"source": "pure", "legal": np.flatnonzero(state.legal).tolist(),
            "policy": choice.probabilities.tolist(), "value": choice.value,
            "visits": choice.visits.tolist(), "q": choice.q.tolist(), "target": choice.target.tolist(),
            "evaluations": choice.evaluations}


def finish(game, state):
    """Replay independently before admitting any outcome into a learner batch."""
    if state.margin != verify_replay(state.size, game["moves"]):
        raise ValueError("Independent scoring disagreement")
    game.update(margin=state.margin, winner=state.winner)


def play_batch(games, spec, block, predict, log, tick):
    """Resume at whole-ply boundaries, reconstructing all earlier superko states exactly."""
    states = [replay(spec.size, g["moves"]) for g in games]
    while True:
        active = [i for i, state in enumerate(states) if not state.done]
        if not active:
            return
        batch = [states[i] for i in active]
        seeds = [stable_seed(spec.job.seed, spec.job.start, "self-play", block, games[i]["index"],
                             len(states[i].moves)) for i in active]
        choices = choose(batch, predict, seeds, spec.job.search, train=True, trials=spec.trials)
        for i, choice in zip(active, choices, strict=True):
            state, game = states[i], games[i]
            if spec.job.search=="alphazero" and (choice.text is None or choice.visits[choice.move]<=0
                    or choice.visits.sum()!=spec.trials):
                raise ValueError("Missing language prediction or visited action")
            game["decisions"].append(record(choice, state))
            game["moves"].append(choice.move)
            states[i] = state.play(choice.move)
            if states[i].done:
                finish(game, states[i])
        # Every game is saved in full. Show one active game per batch on the live board.
        first, choice = active[0], choices[0]
        log.emit("move", block=block, game=games[first]["id"], active=len(active), board=batch[0].rows,
                 prompt=choice.text["prompt"] if choice.text else batch[0].prompt,
                 ply=len(games[first]["moves"]), turn=batch[0].turn, action=coordinate(spec.size, choice.move),
                 last=choice.move, moves=games[first]["moves"].copy(), **games[first]["decisions"][-1])
        tick("move")


def select_games(games, count, seed, block):
    """A seeded uniform shuffle samples positions, so longer games contribute more positions."""
    ids = [f"{g['id']}/{ply}" for g in games for ply in range(len(g["moves"]))]
    if count > len(ids):
        raise ValueError("Insufficient complete games")
    random.Random(stable_seed(seed, "select", block)).shuffle(ids)
    return ids[:count]


def samples(games, ids, source, *, terminal=False):
    """Rebuild inputs independently of the model stream and preserve the exact selected order."""
    selected = set(ids)
    # The source may be a one-pass compressed iterator. Validate while consuming it exactly once.
    repeated = len(selected) != len(ids)
    rows = {}
    for g in games:
        if repeated and g["search"]!="alphazero":
            raise ValueError("Duplicate training position")
        if g["source"] != source or g["margin"] != verify_replay(g["size"], g["moves"]):
            raise ValueError("Origin or outcome mismatch")
        if g["winner"] != int(np.sign(g["margin"])):
            raise ValueError("Wrong result sign")
        s = State(g["size"])
        for ply, (move, d) in enumerate(zip(g["moves"], g["decisions"], strict=True)):
            key = f"{g['id']}/{ply}"
            if key in selected:
                if d["source"] != source or key in rows or d["legal"] != np.flatnonzero(s.legal).tolist():
                    raise ValueError("Position origin, uniqueness or legal mask mismatch")
                target = np.asarray(d["target"], dtype=np.float64)
                if (target.shape != s.legal.shape or not np.isclose(target.sum(),1)
                        or np.any(target < 0) or np.any(target[~s.legal])):
                    raise ValueError("Unusable policy in replay")
                if source == "pure":
                    counts = np.asarray(d["visits"])
                    if g["search"] in ("puct","alphazero") and (not counts.sum() or not np.allclose(target, counts/counts.sum())):
                        raise ValueError("PUCT target differs from visits")
                    if counts[move] == 0:
                        raise ValueError("Unvisited self-play action")
                prompt = s.prompt
                if g["search"]=="alphazero":
                    from .az_model import request

                    prompt = request(d)
                label = d["target"]
                if terminal:
                    from .az_terminal import proof

                    if source!="pure" or g["search"]!="alphazero":
                        raise ValueError("Terminal targets require searched self-play")
                    label = proof(s,d["visits"]).target
                    if label is None:
                        raise ValueError("Excluded pass position in replay")
                rows[key] = {"id": key, "prompt": prompt, "legal": s.legal, "target": label,
                             "outcome": s.turn*g["winner"]}
            s = s.play(move)
    if set(rows) != selected:
        raise ValueError("Incomplete source games")
    return [rows[k] for k in ids]
