"""Uniform sampling over positions in completed games, including earlier actors in this run.

See ReplayBuffer.sample_batch in the pseudocode linked from reports/reviews/30-alphazero.md.
Drawing a flat position ID is equivalent to drawing games by length then a uniform move.
"""
from collections import deque

import numpy as np

from .records import read_lines
from .registry import stable_seed
from .verbal import CFG, TERMINAL_RUN


def pool(folder, block, current=None):
    """The replay window is local to this experiment. Never read opponents or future blocks."""
    games = deque(maxlen=CFG["replay_games"])
    for b in range(1,block+1):
        rows = current if b==block and current is not None else read_lines(folder/"blocks"/f"{b:02d}.jsonl.zst")
        for game in rows:
            if game["actor_block"]!=b-1 or game["source"]!="pure" or game["search"]!="alphazero":
                raise ValueError("Wrong replay source or snapshot")
            games.append(game)
    return list(games)


def draw(games, count, seed, block, run=None):
    """Separate the sampling stream from model initialization, tree search and opening seeds."""
    if run==TERMINAL_RUN:
        from . import az_terminal

        return az_terminal.draw(games,count,seed,block)
    ids = [f"{g['id']}/{ply}" for g in games for ply in range(len(g["moves"]))]
    rng = np.random.default_rng(stable_seed(seed,"language-replay",block))
    return [ids[i] for i in rng.integers(len(ids),size=count)]
