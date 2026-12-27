"""Matched input descriptions. See reports/reviews/53-shared-positions.md for the sampling limits."""
from collections import Counter
from statistics import mean

import numpy as np

from .go import State
from .records import read_lines
from .search import softmax
from .verbal import CFG


def predictions(groups):
    """Count each exact visible input and legal set once per export, irrespective of cache hits."""
    players = {"1":{},"2":{}}
    for group in groups:
        label = group["key"][0]
        if label not in players:
            raise ValueError("Unknown self-play actor")
        for r in group["answers"]:
            legal = r["legal"]
            if legal!=sorted(set(legal)) or not legal or legal[-1]!=CFG["size"]**2:
                raise ValueError("Expected ordered legal actions including pass")
            key = r["prompt"],tuple(legal)
            # Compare unmodified priors. Do not mix in Dirichlet noise or weight repeated simulations.
            p = softmax(np.asarray(r["logits"],dtype=np.float64)[legal])
            players[label].setdefault(key,[]).append((float(p[-1]),float(r["value"])))
    a,b = players.values()
    shared = sorted(a.keys()&b.keys())
    if not shared:
        raise ValueError("No matching prompts and legal sets")
    # Keep one representative in checked game and search order. Bound the mean effect by
    # taking the most and least favorable combinations for every repeated input separately.
    before,after = ([actor[k][0] for k in shared] for actor in (a,b))
    def extreme(x,y):
        return mean(x(p for p,_ in b[k])-y(p for p,_ in a[k]) for k in shared)
    def spread(i):
        return max((max(values)-min(values) for actor in (a,b) for seq in actor.values()
                    if len(seq)>1 for values in [[pair[i] for pair in seq]]),default=0.)
    return {"count":len(shared),"distinct":[len(a),len(b)],
            "pass_rate":[mean(p for p,_ in xs) for xs in (before,after)],
            "value":[mean(v for _,v in xs) for xs in (before,after)],
            "decreased":sum(y[0]<x[0] for x,y in zip(before,after,strict=True)),
            "increased":sum(y[0]>x[0] for x,y in zip(before,after,strict=True)),
            "range":[extreme(min,max),extreme(max,min)],
            "changed":[sum(len(set(xs))>1 for xs in actor.values()) for actor in (a,b)],
            "overlap_changed":sum(any(len(set(d[k]))>1 for d in (a,b)) for k in shared),
            "max_pass":spread(0),"max_value":spread(1),
            "legal_counts":dict(sorted(Counter(str(len(key[1])) for key in shared).items()))}


def openings(path):
    """Compare Black on each complete preselected opening, including those never reached in self-play."""
    inputs = {"1":[],"2":[]}
    histories = {}
    for g in read_lines(path):
        d = g["decisions"][0]
        label = "2" if g["color"]==1 else "1"
        key = g["opening"],d["text"]["prompt"],d["legal"]
        idx = g["opening_id"]
        if (len(g["opening"])%2 or d["role"]!=("player" if label=="2" else "start")
                or idx!=len(inputs[label]) or histories.setdefault(idx,key)!=key):
            raise ValueError("Not a matched Black opening")
        inputs[label].append(dict(d["text"],legal=d["legal"],value=d["value"]))
    out = predictions({"key":[k],"answers":answers} for k,answers in inputs.items())
    if out["count"]!=len(histories) or any(len(x)!=len(histories) for x in inputs.values()):
        raise ValueError("Missing or repeated opening")
    return out


def pass_counts(games):
    """Only a second pass has an exact terminal outcome. Do not impose evaluation rules on training."""
    counts = Counter(dict.fromkeys(("win","won","lose","favorite","lead","played","draw","forced"),0))
    for g in games:
        s = State(g["size"])
        for move,d in zip(g["moves"],g["decisions"],strict=True):
            if s.moves[-1:]==(s.pass_move,):
                if len(s.placements)==1:
                    counts["forced"] += 1
                elif s.turn*s.margin>0:
                    counts["win"] += 1
                    counts["won"] += int(move==s.pass_move)
                elif s.turn*s.margin<0:
                    counts["lose"] += 1
                    counts["favorite"] += int(d["policy"][-1]>max(d["policy"][:-1]))
                    counts["lead"] += int(d["visits"][-1]>max(d["visits"][:-1]))
                    counts["played"] += int(move==s.pass_move)
                else:
                    counts["draw"] += 1
            s = s.play(move)
    return dict(counts)


def training(raw):
    """Derive both views only from the already reconstructed, released games and search answers."""
    from .az_trace import TRAIN

    return {"shared":predictions(read_lines(raw/TRAIN)),
            "passes":[pass_counts(read_lines(raw/"blocks"/f"{b:02}.jsonl.zst")) for b in (1,2)]}


def comparison(d):
    """The scalar is always from the perspective of the player to move."""
    x,y = d["pass_rate"]
    a,b = d["value"]
    return (f"On {d['count']:,} shared inputs, mean probability of passing before search went from "
            f"{x:.2%} to {y:.2%}. It decreased on {d['decreased']:,}, increased on {d['increased']:,} "
            f"and stayed equal on {d['count']-d['increased']-d['decreased']:,}. "
            f"Mean value for the mover went from {a:+.3f} to {b:+.3f}.")
