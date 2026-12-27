"""Independent trees, one synchronous leaf per game and a shared batched predictor.

Exact transitions replace learned dynamics. Compare Mctx action_selection, qtransforms,
seq_halving and policies at https://github.com/google-deepmind/mctx/tree/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src
See reports/standardized-methods-review.md for the deliberate parameter choices.
"""
import math
from dataclasses import dataclass
from functools import cache

import numpy as np

from .go import State
from .registry import DESIGN
from .verbal import CFG as AZ

CFG = DESIGN["search"]


def softmax(logits):
    """Stable normalization over compact legal arrays only."""
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()


@cache
def schedule(candidates, trials):
    """Construct Mctx's sequential-halving schedule of eligible *prior* visit counts."""
    if candidates <= 1:
        return tuple(range(trials))
    rounds = math.ceil(math.log2(candidates))
    eligible = []
    visits = 0
    while len(eligible) < trials:
        repetitions = max(1, trials // (rounds * candidates))
        for _ in range(repetitions):
            eligible.extend([visits]*candidates)
            visits += 1
        candidates = max(2, candidates//2)
    return tuple(eligible[:trials])


def tied_max(scores, rng):
    """Break exact ties only, using the local match stream independently of batch order."""
    first = int(scores.argmax())
    tied = np.flatnonzero(scores == scores[first])
    return int(rng.choice(tied)) if len(tied) > 1 else first


@dataclass
class Decision:
    """The played action, raw prediction, search traces and actual supervision are distinct."""
    move: int
    probabilities: np.ndarray
    value: float
    visits: np.ndarray
    q: np.ndarray
    target: np.ndarray
    evaluations: int
    text: dict | None = None


class Node:
    """Edges store returns for this node's mover. Array indices refer only to legal actions."""

    def __init__(self, state, logits, value, text=None):
        self.text = text
        self.state = state
        self.actions = np.flatnonzero(state.legal)
        if not len(self.actions):
            raise ValueError("No tree search on a terminal position")
        self.logits = np.asarray(logits, dtype=np.float64)[self.actions]
        self.prior = softmax(self.logits)
        self.value = float(value)
        self.visits = np.zeros(len(self.actions), dtype=np.int32)
        self.q = np.zeros_like(self.prior)
        self.count = 0
        self.mean = self.value
        self.children = {}

    def scaled(self):
        """Mctx parent-and-sibling scaling. A neutral trial must not suppress all unseen moves."""
        safe = np.where(self.visits, self.q, self.mean)
        low, high = min(self.mean, safe.min()), max(self.mean, safe.max())
        return np.where(self.visits, (self.q - low) / max(high-low, 1e-8), 0.)

    def az_scores(self, prior, root):
        """Silver et al. Science supplementary methods p.17. See reports/reviews/30-alphazero.md."""
        # The initial expansion of a child counted one simulation. A new root has none.
        n = self.count + int(not root)
        c = AZ["pb_init"] + math.log1p((n+1)/AZ["pb_base"])
        return self.q + c*prior*math.sqrt(n)/(self.visits+1)

    def puct(self, prior, rng, *, raw=False, root=False):
        """Choose the prior leader on the initially tied, zero-visit AlphaZero root."""
        if raw:
            return tied_max(prior if root and not self.count else self.az_scores(prior,root), rng)
        t = 1 + self.count
        c = CFG["pb_init"] + math.log1p((t+1) / CFG["pb_base"])
        return tied_max(self.scaled() + c * math.sqrt(t) * prior / (1 + self.visits), rng)

    def completed(self):
        """Gumbel completion uses prior-weighted visited Q, not a visit-weighted average."""
        if not self.count:
            return np.zeros_like(self.prior)
        done = self.visits > 0
        w = np.maximum(self.prior[done], np.finfo(np.float32).tiny)
        weighted = np.dot(self.q[done], w) / w.sum()
        mixed = (self.value + self.count * weighted) / (1 + self.count)
        q = np.where(done, self.q, mixed)
        scale = (CFG["gumbel_visit"] + self.visits.max()) * CFG["gumbel_scale"]
        return scale * (q - q.min()) / max(np.ptp(q), 1e-8)

    def improved(self):
        """The policy-improvement label has no exploratory Gumbel term."""
        return softmax(self.logits + self.completed())

    def expand_array(self, legal_values):
        """Return to board coordinates with exact zeros in forbidden slots."""
        full = np.zeros(self.state.pass_move+1, dtype=legal_values.dtype)
        full[self.actions] = legal_values
        return full


def backup(path, child_value):
    """Convert from leaf-to-play to each parent-to-play, once per edge."""
    for node, idx in reversed(path):
        child_value = -child_value
        node.count += 1
        node.visits[idx] += 1
        node.q[idx] += (child_value - node.q[idx]) / node.visits[idx]
        node.mean += (child_value - node.mean) / (node.count + 1)


class Tree:
    """Own exploration draws and tree statistics for one move only."""

    def __init__(self, root, seed, kind, train, trials):
        self.root, self.kind, self.train, self.trials = root, kind, train, trials
        self.rng = np.random.default_rng(seed)
        self.evaluations = 1
        n = len(root.actions)
        self.prior = root.prior
        if kind in ("puct", "alphazero") and train:
            fraction = (AZ if kind=="alphazero" else CFG)["noise_fraction"]
            alpha = AZ["dirichlet_alpha"] if kind=="alphazero" else CFG["concentration"]/n
            eta = self.rng.dirichlet(np.full(n, alpha))
            self.prior = (1 - fraction)*root.prior + fraction*eta
        if kind == "gumbel":
            self.gumbels = self.rng.gumbel(size=n)
            self.schedule = schedule(min(CFG["gumbel_candidates"], n, trials), trials)

    def candidate(self, count):
        """Restrict the root race to the candidates still eligible in this round."""
        score = self.gumbels + self.root.logits + self.root.completed()
        return int(np.where(self.root.visits == count, score, -np.inf).argmax())

    def descend(self):
        """Walk to a fresh leaf or terminal edge. Never evaluate an ended position."""
        node = self.root
        path = []
        while True:
            if self.kind in ("puct", "alphazero"):
                i = node.puct(self.prior if node is self.root else node.prior, self.rng,
                              raw=self.kind=="alphazero", root=node is self.root)
            elif node is self.root:
                i = self.candidate(self.schedule[node.count])
            else:
                i = int((node.improved() - node.visits / (1 + node.count)).argmax())
            path.append((node, i))
            child = node.children.get(i)
            if child is None:
                state = node.state.play(int(node.actions[i]))
                if state.done:
                    backup(path, state.winner * state.turn)
                    return None
                return state, path
            node = child

    def decide(self):
        """Training samples from visits in PUCT. Gumbel acting and target use different formulas."""
        r = self.root
        if self.kind == "direct":
            move, target = tied_max(r.logits, self.rng), r.prior
        else:
            if r.count != self.trials or r.visits.sum() != self.trials:
                raise RuntimeError("Search traversal budget mismatch")
            if self.kind in ("puct", "alphazero"):
                target = r.visits / self.trials
                # The cutoff changes how an action is played. It never makes the visit target one-hot.
                sample = self.train and (self.kind!="alphazero" or len(r.state.moves)<AZ["sampling_moves"])
                move = self.rng.choice(len(target), p=target) if sample else tied_max(r.visits,self.rng)
            else:
                target = r.improved()
                move = self.candidate(r.visits.max())
        return Decision(int(r.actions[move]), r.expand_array(r.prior), r.value,
                        r.expand_array(r.visits), r.expand_array(r.q), r.expand_array(target),
                        self.evaluations, r.text)


def expand(states, predict):
    """Isolate inference and fail immediately on invalid network output."""
    if any(s.done for s in states):
        raise ValueError("Terminal position in inference batch")
    outputs = predict(states)
    logits, values = outputs[:2]
    traces = outputs[2] if len(outputs)==3 else [None]*len(states)
    if np.shape(logits) != (len(states), states[0].pass_move+1) or np.shape(values) != (len(states),):
        raise ValueError("Actor must return one logit vector and scalar value per board")
    if not np.isfinite(logits).all() or not (np.abs(values) <= 1).all():
        raise FloatingPointError("Nonfinite logits or invalid value predictions")
    return [Node(s, scores, v, t) for s, scores, v, t in zip(states, logits, values, traces, strict=True)]


def choose(states: list[State], predict, seeds, kind="puct", train=False, trials=None):
    """Batch across games, never across sequential trials in one game."""
    if not states:
        return []
    if kind not in {"direct", "puct", "gumbel", "alphazero"}:
        raise ValueError(kind)
    trials = CFG["simulations"] if trials is None else trials
    if trials < 1:
        raise ValueError("Positive simulation count required")
    trees = [Tree(node, seed, kind, train, trials)
             for node, seed in zip(expand(states, predict), seeds, strict=True)]
    for _ in range(trials if kind != "direct" else 0):
        pending = []
        for tree in trees:
            leaf = tree.descend()
            if leaf is not None:
                pending.append((tree, *leaf))
        if pending:
            nodes = expand([s for _, s, _ in pending], predict)
            for (tree, _, path), child in zip(pending, nodes, strict=True):
                parent, idx = path[-1]
                parent.children[idx] = child
                tree.evaluations += 1
                backup(path, child.value)
    return [tree.decide() for tree in trees]
