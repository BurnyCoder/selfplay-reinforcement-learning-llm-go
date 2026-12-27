"""An independent, serial CPU reconstruction of AlphaZero search given logged evaluations.

Revisit the compact legal-action tree in revision 50923a5 without importing the
production selector, backup, planner or search driver. See reports/reviews/48-search-replay.md.
"""
import math
from collections import Counter

import numpy as np

from .az_numbers import DigitCodec
from .verbal import CFG


def maximum(scores,rng):
    """The registered tie rule consumes a draw only for an exact tie."""
    tied = np.flatnonzero(scores==scores.max())
    return int(rng.choice(tied)) if len(tied)>1 else int(tied[0])


def checked(codec,entry):
    """Check all readable outputs against the original token IDs, including unseen leaves."""
    tokens,v = entry["tokens"],entry["value"]
    if codec.validate(tokens)!=entry["stop"] or codec.decode(tokens[:-1])!=entry["reason"]:
        raise ValueError("Unfinished or altered leaf text")
    if isinstance(codec,DigitCodec):
        scores,value = codec.parse(entry)
        if entry["logits"]!=scores or value!=v:
            raise ValueError("Incorrect leaf digit or parsed value")
    else:
        p = entry["wdl"]
        if (len(p)!=3 or min(p)<0 or abs(sum(p)-1)>2e-6 or
                not math.isclose(p[0]-p[2],v,abs_tol=1e-7)):
            raise ValueError("Incorrect signed mover value")
    if len(entry["logits"])!=82 or not np.isfinite(entry["logits"]).all() or not -1<=v<=1:
        raise ValueError("Invalid network return")


class Answers:
    """Only logged answers matching the complete visible question and exact legal set can be consumed."""

    def __init__(self,codec,rows):
        self.codec = codec
        self.available = {}
        for row in rows:
            checked(codec,row)
            key = row["prompt"],tuple(row["legal"])
            if key in self.available:
                raise ValueError("Ambiguous leaf answer")
            self.available[key] = [row,row["uses"]]

    def read(self,s):
        key = self.codec.prefix(s),tuple(np.flatnonzero(s.legal))
        item = self.available.get(key)
        if not item or item[1]<1:
            raise ValueError("Missing or repeated tree prediction")
        item[1] -= 1
        return item[0]

    def done(self):
        if any(n for _,n in self.available.values()):
            raise ValueError("Unconsumed search predictions")


class Position:
    """Store the sum for the parent mover directly, independently of Hu's child statistics."""

    def __init__(self,s,answers):
        self.state = s
        row = answers.read(s)
        self.output = {k:v for k,v in row.items() if k not in ("uses","legal")}
        self.legal = np.flatnonzero(s.legal)
        scores = np.asarray(row["logits"],dtype=np.float64)[self.legal]
        u = np.exp(scores-np.max(scores))
        self.p = u/np.sum(u)
        self.w = np.zeros_like(self.p)
        self.n = np.zeros(len(u),dtype=int)
        self.children = {}

    def mean(self):
        return self.w/np.maximum(self.n,1)

    def select(self,rng,root):
        # The root starts at zero visits. Reaching a non-root position cost its initial visit.
        n = self.n.sum().item()+int(not root)
        if not n:
            return maximum(self.p,rng)
        base = CFG["pb_base"]
        c = CFG["pb_init"]+math.log((n+base+1)/base)
        return maximum(self.mean()+c*self.p*(math.sqrt(n)/(1+self.n)),rng)


def reconstruct(state,d,action,seed,train,trials,answers,*,trace=None):
    """Replay every path, explicitly signing each value by comparing the movers' colors."""
    rng = np.random.default_rng(seed)
    root = Position(state,answers)
    if {k:v for k,v in d["text"].items() if k!="move"}!=root.output:
        raise ValueError("Root differs from the submitted answer")
    if d["value"]!=root.output["value"] or not np.array_equal(root.p,np.asarray(d["policy"])[root.legal]):
        raise ValueError("Root prediction mismatch")
    if train:
        noise = rng.dirichlet([CFG["dirichlet_alpha"]]*len(root.legal))
        eps = CFG["noise_fraction"]
        root.p = (1-eps)*root.p+eps*noise
    if trace is not None:
        # Only the two reported illustrations request this view. No new random draws.
        trace["prior"] = {int(i):float(p) for i,p in zip(root.legal,root.p,strict=True)}
        trace["sequence"] = []
    counts = Counter(moves=1,simulations=trials,queries=1)
    for _ in range(trials):
        node,path = root,[]
        while True:
            index = node.select(rng,node is root)
            if trace is not None and node is root:
                trace["sequence"].append(int(node.legal[index]))
            path.append((node,index))
            if index in node.children:
                node = node.children[index]
                continue
            leaf = node.state.play(int(node.legal[index]))
            if leaf.done:
                # The referee reports the result for Black. No network request is permitted.
                black = leaf.winner
                counts["terminal"] += 1
            else:
                child = node.children[index] = Position(leaf,answers)
                black = leaf.turn*child.output["value"]
                counts["queries"] += 1
            break
        for parent,j in path:
            parent.n[j] += 1
            parent.w[j] += black*parent.state.turn
        counts["depth_sum"] += len(path)
        counts["first_edge_only"] += len(path)==1
    counts["visit_tie"] = int(np.count_nonzero(root.n==root.n.max())>1)
    counts["all_single"] = int(root.n.max()==1)
    play = (rng.choice(len(root.n),p=root.n/trials) if train and len(state.moves)<CFG["sampling_moves"]
            else maximum(root.n,rng))
    visits,q = np.zeros(82,dtype=int),np.zeros(82)
    visits[root.legal],q[root.legal] = root.n,root.mean()
    if (action!=root.legal[play] or counts["queries"]!=d["evaluations"]
            or not np.array_equal(visits,d["visits"]) or not np.array_equal(q,d["q"])
            or not np.array_equal(visits/trials,d["target"])):
        raise ValueError("Search replay differs from saved action, counts, Q or policy target")
    return counts
