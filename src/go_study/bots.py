"""Fixed, non-learning opponents for the registered match panels."""
import random

from .go import geometry


def eye(state, move):
    """Apply the local eye heuristic, not a proof of life.

    See https://github.com/maxpumperla/deep_learning_and_the_game_of_go/blob/master/code/dlgo/agent/helpers.py
    At a boundary all on-board diagonals must be friendly, in the interior at least three.
    """
    n = state.size
    own = state.black if state.turn == 1 else state.white
    if geometry(n)[2][move] & ~own:
        return False
    y, x = divmod(move, n)
    corners = [bool(own & (1 << (j*n+i))) for j in (y-1,y+1) for i in (x-1,x+1)
               if 0 <= i < n and 0 <= j < n]
    return sum(corners) >= min(3, len(corners))


def basic(name, state, seed):
    """Use a separate seed per decision so paired matches cannot shift the RNG stream."""
    if state.done:
        raise ValueError("Opponent asked to play after two passes")
    rng = random.Random(seed)
    if name == "uniform":
        return rng.choice(list(state.placements))
    if name not in ("tactical", "eye"):
        raise ValueError(name)
    if name == "tactical":
        enemy = int(state.turn == 1)
        before = state.stones[enemy].bit_count()
        kills = {a: before - pair[enemy].bit_count() for a,pair in state.placements.items()}
        best = max(kills.values())
        if best:
            return rng.choice([a for a in kills if kills[a] == best])
    choices = [a for a in state.placements if a != state.pass_move and not eye(state, a)]
    return rng.choice(choices) if choices else state.pass_move
