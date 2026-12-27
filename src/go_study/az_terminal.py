"""Training-only projection of root visits for outcomes proven by consecutive passes.

See reports/terminal-protocol.md. Adapt the proven-win and proven-loss treatment in
https://github.com/QueensGambit/CrazyAra/blob/500da21e0bd9152657adbbc6118f3ebbc660e449/engine/src/node.cpp#L923-L947
without altering any node, action choice, actor inference or game reward.
"""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .go import State, verify_replay
from .registry import DESIGN, stable_seed
from .verbal import SOLVER


@dataclass(frozen=True)
class Proof:
    """A missing policy means no visited move supports the declared training target."""

    target: list[float] | None
    focus: bool
    rule: str


def proof(state,visits):
    """Only passing ends a game here. An opponent winning reply refutes a first pass."""
    n = np.asarray(visits)
    if (state.done or n.shape!=state.legal.shape or not np.issubdtype(n.dtype,np.integer)
            or n.min()<0 or n[~state.legal].any() or n.sum()<=0):
        raise ValueError("Invalid live root counts")
    # Use actual legal transitions. A first pass that gives no winning reply is unresolved.
    child = state.play(state.pass_move)
    end = child if child.done else child.play(child.pass_move)
    result = state.turn*end.winner
    if child.done and result>0:
        if n[-1]==0:
            return Proof(None,False,"missed_win")
        kept = np.zeros_like(n)
        kept[-1] = n[-1]
        return Proof((kept/kept.sum()).tolist(),True,"win")
    if result<0 and n[-1]>0:
        if n.sum()==n[-1]:
            return Proof(None,False,"no_alternative")
        kept = n.copy()
        kept[-1] = 0
        return Proof((kept/kept.sum()).tolist(),True,"loss" if child.done else "reply")
    return Proof((n/n.sum()).tolist(),child.done,"unchanged")


class Unsupported(ValueError):
    """No normalized target can be formed from these legal visit counts."""


def audit_policy(state,visits):
    """Rebuild the policy independently from the prefix using sgfmill for area scoring."""
    # A pass never changes the stones. See rules 6–10 at https://tromp.github.io/go.html .
    p = state.size**2
    second = state.moves[-1:]==(p,)
    history = list(state.moves)+[p]*(1 if second else 2)
    score = verify_replay(state.size,history)*(-1 if len(state.moves)%2 else 1)
    if score>0 and second:
        keep = {p}
    else:
        keep = set(range(p if score<0 else p+1))
    total = sum(v for a,v in enumerate(visits) if a in keep)
    if not total:
        raise Unsupported("Unvisited target entered the replay")
    return [v/total if i in keep else 0. for i,v in enumerate(visits)]


def positions(games):
    """Enumerate in archived game order, then by increasing ply. Do not query future moves."""
    for game in games:
        s = State(game["size"])
        for ply,(m,d) in enumerate(zip(game["moves"],game["decisions"],strict=True)):
            yield f"{game['id']}/{ply}",s,d,proof(s,d["visits"]),s.turn*game["winner"]
            s = s.play(m)
        if not s.done or s.winner!=game["winner"]:
            raise ValueError("Invalid completed game")


def focused_count(count,block):
    """The first half of the first training block emphasizes pass decisions."""
    return int(count*SOLVER["curriculum_fraction"]) if block==1 else 0


def draw(games,count,seed,block):
    """Keep the original number of updates and independent replay randomness."""
    focus,eligible = [],[]
    for key,_,_,proof_row,_ in positions(games):
        if proof_row.target is not None:
            eligible.append(key)
            if proof_row.focus:
                focus.append(key)
    rng = np.random.default_rng(stable_seed(seed,SOLVER["replay_stream"],block))
    first = focused_count(count,block)
    if not eligible or (first and not focus):
        raise ValueError("Empty terminal replay pool")
    ids = [focus[i] for i in rng.integers(len(focus),size=first)] if first else []
    ids.extend(eligible[i] for i in rng.integers(len(eligible),size=count-first))
    return ids


def counts(games,order):
    """Count eligible and excluded roots once, and signed rewards per actual replay draw."""
    draws = Counter(order)
    out = Counter(dict.fromkeys(("positions","eligible","focused","changed","draws","affected_draws",
                                 "missed_win","no_alternative","win","loss","reply","unchanged",
                                 "draw_wins","draw_losses","draw_ties"),0))
    for key,state,d,label,z in positions(games):
        out["positions"] += 1
        out[label.rule] += 1
        if label.target is None:
            try:
                audit_policy(state,d["visits"])
            except Unsupported:
                pass
            else:
                raise ValueError("Independent audit retained an excluded sample")
            continue
        if audit_policy(state,d["visits"])!=label.target:
            raise ValueError("Independent pass proof disagrees")
        v = np.asarray(d["visits"])
        different = not np.array_equal(label.target,v/v.sum())
        k = draws.pop(key,0)
        out["eligible"] += 1
        out["focused"] += int(label.focus)
        out["changed"] += int(different)
        out["draws"] += k
        out["affected_draws"] += k*int(different)
        out[{1:"draw_wins",0:"draw_ties",-1:"draw_losses"}[z]] += k
    if draws or out["draws"]!=len(order):
        raise ValueError("Draws include an unknown or excluded position")
    return dict(out)


def needed(panels):
    """Enable the fork only after both controls and the last qualifying panel are complete."""
    from .az_match import qualify

    if "primary" not in panels:
        raise ValueError("Missing primary comparison")
    expected = {"primary","uniform-start","uniform-final"}
    if qualify(panels["primary"]["scores"]):
        expected.add("repeat")
    if set(panels)!=expected:
        raise ValueError("Incomplete or unexpected comparison panels")
    for key,row in panels.items():
        n = SOLVER["uniform_pairs_per_length" if key.startswith("uniform-") else "pairs_per_length"]
        scores = row["scores"]
        outcomes = [scores[k] for k in ("wins","draws","losses")]
        if (any(type(x) is not int or x<0 for x in outcomes) or sum(outcomes)!=scores["games"]
                or scores["games"]!=2*n*len(DESIGN["evaluation"]["lengths"])):
            raise ValueError("Incomplete comparison denominator")
    return "repeat" not in panels or not qualify(panels["repeat"]["scores"])
