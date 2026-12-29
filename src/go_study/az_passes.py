"""Check pass behavior in completed matches. No change to training, play or result selection.

The algebra and the timing of the diagnostic are in reports/reviews/51-pass-decisions.md.
"""
from collections import Counter
from math import floor, log1p, sqrt

import numpy as np

from .az_search import AlphaTree
from .go import coordinate, replay
from .search import Node
from .uniform_audit import observe
from .verbal import CFG


def limit(prior,budget):
    """Worst-case visits to a known losing second pass with at least budget legal actions."""
    # For every re-selection some action is still untried, hence scores at least zero.
    # Therefore -1 + c(N) p sqrt(N)/(1+r) >= 0, where r is the previous pass count.
    n = budget-1
    c = CFG["pb_init"]+log1p((n+1)/CFG["pb_base"])
    return max(1,floor(c*prior*sqrt(n)+1e-12))


def add_choice(counts,s,move,d):
    """Use one perspective per player and the exact area margin before deciding."""
    observe(counts,s,move,s.turn)
    if len(s.placements)==1 or s.moves[-1:]!=(s.pass_move,):
        return
    margin = s.turn*s.margin
    if margin>0:
        counts["can_win"] += 1
        counts["won_by_pass"] += int(move==s.pass_move)
        if d["role"]!="uniform":
            counts["unvisited_win"] += int(d["visits"][-1]==0)
    if margin<0:
        counts["can_lose"] += 1
        if d["role"]=="uniform":
            return
        visits = d["visits"]
        if len(s.placements)>=sum(visits) and visits[-1]>limit(d["policy"][-1],sum(visits)):
            raise ValueError("Signed pass visit bound violated")
        if move==s.pass_move:
            counts["lost_on_tie"] += int(visits.count(max(visits))>1)


def stress(raw):
    """Counterfactual tree search only. The archived model never evaluated these missing leaves."""
    case, = raw["losses"]
    g,d = raw["games"][case["index"]],case["last"]
    s = replay(g["size"],g["moves"][:-1])
    p = np.asarray(d["policy"])
    n = CFG["trials"]
    if s.moves[-1]!=s.pass_move or s.turn*s.margin>=0 or len(s.placements)<n:
        raise ValueError("Need a losing second pass with an untried alternative throughout search")
    logits = np.log(p,out=np.zeros_like(p),where=s.legal)
    rows = []
    for z in (-1,0,1):
        tree = AlphaTree(Node(s,logits,d["value"]),d["seed"],False,n)
        for _ in range(n):
            # Real terminal rewards override the simulated network in all three searches.
            edge = tree.descend()
            if edge is not None:
                child,node = edge
                tree.complete(node,Node(child,np.zeros_like(p),z*s.turn*child.turn))
        result = tree.decide()
        bound = limit(p[-1],n)
        if result.q[-1]!=-1 or result.visits[-1]>bound or not np.allclose(p,result.probabilities):
            raise ValueError("Counterfactual tree violated the signed terminal check")
        rows.append({"for_root":z,"action":coordinate(s.size,result.move),"pass_visits":int(result.visits[-1]),
                     "best_other":int(result.visits[:-1].max()),"limit":bound,"budget":n})
    return rows


def display(panels):
    """Generate the same comparison rows for the site, model card, reports and manuscript."""
    rows = []
    for key,label in (("primary","Primary"),("repeat","Reserve"),("uniform-start","vs start"),
                      ("uniform-final","vs final")):
        if key not in panels:
            continue
        choices = panels[key]["choices"]
        actors = (key.split("-")[1],"uniform") if key.startswith("uniform-") else ("final","start")
        for actor in actors:
            c = Counter(choices[actor])
            name = actor.title()+" · "+label if actor!="uniform" else "Bot "+label
            if key.startswith("uniform-") and actor!="uniform":
                name = actor.title()+" vs bot"
            rows.append([name,f"{c['passes']}/{c['player']}",f"{c['uniform_on_player']:.2f}",c["behind"],
                         c["capture"],f"{c['ends_loss']}/{c['can_lose']}",
                         f"{c['won_by_pass']}/{c['can_win']}",c["forced_player"]])
    return {"columns":["Player","Passes / choices","Expected","Behind","Capture","Lost / available",
                       "Won / available","Forced"],
            "rows":rows,
            "note":("Opening moves and forced passes are excluded from choices. Expected sums the chance "
                    "of a uniform pass on each of that player’s actual turns with alternatives. Behind "
                    "and Capture count passes while trailing on area and with a legal capture, which can overlap. "
                    "Lost and Won show losing and winning second passes taken out of the opportunities "
                    "for each outcome. With no opportunities the fraction is unresolved (0/0). "
                    "Only the conditional pass experiment predicts a lower losing fraction after training "
                    "against the starting player. The players encounter different states. Longer games count more.")}


def details(panels):
    """Where was an immediate win never explored, or a terminal loss taken on a tie?"""
    lines = []
    for key in ("primary","repeat","uniform-start","uniform-final"):
        if key in panels:
            for a,c in panels[key]["choices"].items():
                if a!="uniform":
                    lines.append(f"{key} / {a} · {c.get('unvisited_win',0)} of {c.get('can_win',0)} "
                                 f"winning second passes unvisited, {c.get('lost_on_tie',0)} of "
                                 f"{c.get('ends_loss',0)} chosen losing second passes tied for most visits.")
    return " ".join(lines)


def markdown(panels):
    """The secondary prediction in reports/terminal-protocol.md never decides a match."""
    d = display(panels)
    return "\n".join(["### When did each player pass?","","| "+" | ".join(d["columns"])+" |",
                      "|---|"+"---:|"*(len(d["columns"])-1),
                      *("| "+" | ".join(map(str,row))+" |" for row in d["rows"]),"",d["note"]])
