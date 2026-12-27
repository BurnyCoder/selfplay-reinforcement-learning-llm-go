"""Adapt Michael Hu's AlphaZero tree to batched Qwen inference and immutable Go states.

https://github.com/michaelnny/alpha_zero/blob/41ec8d65b3db3ef94949e006f25475c0a4624bb0/alpha_zero/core/mcts_v2.py#L363-L448
Each board sends at most one leaf to the network per traversal. No virtual loss or extra playouts.
"""
import numpy as np

from . import hu_mcts as mcts
from .search import Decision, tied_max
from .verbal import CFG


class AlphaTree:
    """Budget one root prediction plus the declared number of traversed edges out of the root."""

    def __init__(self, prediction, seed, train, trials):
        self.root, self.train, self.trials = prediction, train, trials
        self.rng = np.random.default_rng(seed)
        self.evaluations = 1
        self.node = mcts.Node(prediction.state.turn, prediction.state.pass_move+1, parent=mcts.DummyNode())
        self.prior = prediction.expand_array(prediction.prior)
        mcts.expand(self.node,self.prior)
        self.positions = {self.node:prediction.state}
        if train:
            mcts.add_dirichlet_noise(self.node,prediction.state.legal,self.rng,
                                     CFG["noise_fraction"],CFG["dirichlet_alpha"])

    def descend(self):
        """Use the source selection and parent links. A terminal leaf needs no model prediction."""
        node = self.node
        state = self.positions[node]
        while node.is_expanded:
            node = mcts.best_child(node,state.legal,CFG["pb_base"],CFG["pb_init"],-state.turn,
                                   lambda scores: tied_max(scores,self.rng))
            if node not in self.positions:
                self.positions[node] = state.play(node.move)
            state = self.positions[node]
            if state.done:
                mcts.backup(node,float(state.winner*state.turn))
                return None
        return state,node

    def complete(self,node,prediction):
        """The value enters the source backup from this leaf's perspective."""
        if prediction.state is not self.positions[node] or node.to_play!=prediction.state.turn:
            raise ValueError("AlphaZero prediction assigned to the wrong leaf")
        mcts.expand(node,prediction.expand_array(prediction.prior))
        mcts.backup(node,prediction.value)
        self.evaluations += 1

    def decide(self):
        """Preserve raw visit targets, even when playing a most visited move. Allow pass throughout."""
        visits = self.node.child_N
        if self.node.N!=self.trials or visits.sum()!=self.trials:
            raise RuntimeError("Search traversal budget mismatch")
        target = mcts.generate_search_policy(visits,1.0,self.root.state.legal)
        if self.train and len(self.root.state.moves)<CFG["sampling_moves"]:
            move = int(self.rng.choice(len(target),p=target))
        else:
            move = tied_max(visits,self.rng)
        # The source records each child's value for its mover. Reports use the parent's perspective.
        return Decision(move,self.prior,self.root.value,visits,-self.node.child_Q(),target,
                        self.evaluations,self.root.text)
