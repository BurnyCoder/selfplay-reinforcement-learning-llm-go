"""Descriptive checks specified in reports/reviews/37-first-search.md before block one.

Search uses Michael Hu's signs internally. The archive uses the perspective of
the player to move for v, Q and the signed outcome, as in az_search.AlphaTree.decide.
"""
from math import fsum

import numpy as np

ROOT_MEANS = ("root_value","favored","backed_up","opposite","network_error","search_error","zero_error")


def terminal_edge(state,decision):
    """Each visit to a second pass must return the actual score sign, even if not chosen."""
    # A second pass changes the turn and ends the game, leaving area unchanged.
    if (state.moves[-1:]==(state.pass_move,) and decision["visits"][-1]
            and decision["q"][-1]!=state.turn*state.play(state.pass_move).winner):
        raise ValueError("Backed-up terminal result has the wrong sign")


def root_stats(d,z):
    """One unit of weight per turn. Q already averages every visit to an action."""
    n = np.asarray(d["visits"])
    q = np.asarray(d["q"],dtype=np.float64)
    v = float(d["value"])
    if (q.shape!=n.shape or n.ndim!=1 or not np.issubdtype(n.dtype,np.integer) or
            (n<0).any() or n.sum()<=0 or np.any(q[n==0]) or not np.isfinite(q).all()
            or np.any(np.abs(q)>1) or not -1<=v<=1 or z not in (-1,0,1)):
        raise ValueError("Invalid signed value or search return")
    backed = fsum(n*q)/int(n.sum())
    # A zero on either side has no sign, so it never counts as a reversal.
    return {"root_value":v,"favored":int(v>0),"backed_up":backed,"opposite":int(v*backed<0),
            "network_error":(v-z)**2,"search_error":(backed-z)**2,"zero_error":z**2}


def table(rows):
    """Compare errors on the exact same turns, including turns never drawn into replay."""
    out = ["### Outcome predictions on every played turn",
           "",
           "| Block | Turns | Mean value | Favors mover | Mean search return | Opposite signs | Value MSE | Search MSE | Zero MSE |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        out.append(f"| {row['block']} | {row['positions']:,} | {row['root_value']:+.3f} | {row['favored']:.1%} | "
                   f"{row['backed_up']:+.3f} | {row['opposite']:.1%} | {row['network_error']:.4f} | "
                   f"{row['search_error']:.4f} | {row['zero_error']:.4f} |")
    out.extend(["", ("Each turn counts once, so a long game contributes more turns. Value is the network’s "
                "prediction for the mover. Search return is the average edge return weighted by visits. "
                "Opposite signs means their product is strictly negative. Mean squared error (MSE) compares "
                "each prediction to the mover’s final result, win +1, draw 0 or loss −1. The zero column "
                "always predicts a draw. These are exploratory checks of self-play. Each game’s choices help "
                "determine the target. Differences between blocks can reflect changes in positions or opponents."),
                "", ("[Definitions and timing](../../reviews/37-first-search.md) · "
                "[Recompute](../../../src/go_study/az_diagnostics.py)")])
    return "\n".join(out)
