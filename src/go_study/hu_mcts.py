# Copyright (c) 2023 Michael Hu.
# This code is part of the book "The Art of Reinforcement Learning: Fundamentals, Mathematics, and Implementation with Python.".
# This project is released under the MIT License.
# See the accompanying LICENSE file for details.

"""Selected AlphaZero search components from Michael Hu's implementation, derived from Minigo.

https://github.com/michaelnny/alpha_zero/blob/41ec8d65b3db3ef94949e006f25475c0a4624bb0/alpha_zero/core/mcts_v2.py#L56-L298
The MIT notice is in hu_mcts.LICENSE. See reports/reviews/31-upstream.md for changes.
Modified for float64 rewards, integer visits, explicit ties and seeded legal root noise.
The prior and backup still use the original child-to-move sign convention.
"""

import collections
import math
from typing import Any

import numpy as np


class DummyNode:
    """A place holder to make computation possible for the root node."""

    def __init__(self):
        self.parent = None
        self.child_W = collections.defaultdict(float)
        self.child_N = collections.defaultdict(float)


class Node:
    """Node in the MCTS search tree."""

    def __init__(
        self,
        to_play: int,
        num_actions: int,
        move: int | None = None,
        parent: Any = None,
    ) -> None:
        """
        Args:
            to_play: the id of the current player.
            num_actions: number of total actions, including illegal move.
            prior: a prior probability of the node for a specific action, could be empty in case of root node.
            move: the action associated with the prior probability.
            parent: the parent node, could be a `DummyNode` if this is the root node.
        """

        self.to_play = to_play
        self.move = move
        self.parent = parent
        self.num_actions = num_actions
        self.is_expanded = False

        self.child_W = np.zeros(num_actions, dtype=np.float64)
        self.child_N = np.zeros(num_actions, dtype=np.int32)
        self.child_P = np.zeros(num_actions, dtype=np.float64)

        self.children: dict[int, Node] = {}


    def child_U(self, c_puct_base: float, c_puct_init: float) -> np.ndarray:
        """Returns a 1D numpy.array contains prior score for all child."""
        pb_c = math.log((1 + self.N + c_puct_base) / c_puct_base) + c_puct_init
        return pb_c * self.child_P * (math.sqrt(self.N) / (1 + self.child_N))

    def child_Q(self):
        """Returns a 1D numpy.array contains mean action value for all child."""
        # Avoid division by zero
        child_N = np.where(self.child_N > 0, self.child_N, 1)

        return self.child_W / child_N

    @property
    def N(self):
        """The number of visits for current node is stored at parent's level."""
        return self.parent.child_N[self.move]

    @N.setter
    def N(self, value):
        self.parent.child_N[self.move] = value

    @property
    def W(self):
        """The total value for current node is stored at parent's level."""
        return self.parent.child_W[self.move]

    @W.setter
    def W(self, value):
        self.parent.child_W[self.move] = value




def best_child(
    node: Node,
    legal_actions: np.ndarray,
    c_puct_base: float,
    c_puct_init: float,
    child_to_play: int,
    choose_max,
) -> Node:
    """Returns best child node with maximum action value Q plus an upper confidence bound U.
    And creates the selected best child node if not already exists.

    Args:
        node: the current node in the search tree.
        legal_actions: a 1D bool numpy.array mask for all actions,
                where `1` represents legal move and `0` represents illegal move.
        c_puct_base: a float constant determining the level of exploration.
        c_puct_init: a float constant determining the level of exploration.
        child_to_play: the player id for children nodes.
        choose_max: a local seeded tie breaker over masked scores.

    Returns:
        The best child node corresponding to the UCT score.

    Raises:
        ValueError:
            if the node instance itself is a leaf node.
    """
    if not node.is_expanded:
        raise ValueError('Expand leaf node first.')

    # The child Q value is evaluated from the opponent perspective.
    # when we select the best child for node, we want to do so from node.to_play's perspective,
    # so we always switch the sign for node.child_Q values, this is required since we're talking about two-player, zero-sum games.
    ucb_scores = -node.child_Q() + node.child_U(c_puct_base, c_puct_init)

    # Exclude illegal actions, note in some cases, the max ucb_scores may be zero.
    ucb_scores = np.where(legal_actions == 1, ucb_scores, -9999)

    # The unvisited root has zero exploration bonus on every edge. Use its prior for that tie.
    if not node.N:
        ucb_scores = np.where(legal_actions, node.child_P, -np.inf)
    move = choose_max(ucb_scores)

    assert legal_actions[move] == 1

    if move not in node.children:
        node.children[move] = Node(to_play=child_to_play, num_actions=node.num_actions, move=move, parent=node)

    return node.children[move]


def expand(node: Node, prior_prob: np.ndarray) -> None:
    """Expand all actions, including illegal actions.

    Args:
        node: current leaf node in the search tree.
        prior_prob: 1D numpy.array contains prior probabilities of the state for all actions.

    Raises:
        ValueError:
            if node instance already expanded.
            if input argument `prior` is not a valid 1D float numpy.array.
    """
    if node.is_expanded:
        raise RuntimeError('Node already expanded.')
    if (
        not isinstance(prior_prob, np.ndarray)
        or len(prior_prob.shape) != 1
        or prior_prob.dtype not in (np.float32, np.float64)
    ):
        raise ValueError(f'Expect `prior_prob` to be a 1D float numpy.array, got {prior_prob}')

    node.child_P = prior_prob
    node.is_expanded = True


def backup(node: Node, value: float) -> None:
    """Update statistics of the this node and all traversed parent nodes.

    Args:
        node: current leaf node in the search tree.
        value: the evaluation value evaluated from current player's perspective.

    Raises:
        ValueError:
            if input argument `value` is not float data type.
    """

    if not isinstance(value, float):
        raise TypeError(f'Expect `value` to be a float type, got {type(value)}')

    while isinstance(node, Node):
        node.N += 1
        node.W += value
        node = node.parent
        value = -1 * value


def add_dirichlet_noise(node: Node, legal_actions: np.ndarray, rng, eps: float = 0.25, alpha: float = 0.03) -> None:
    """Add dirichlet noise to a given node.

    Args:
        node: the root node we want to add noise to.
        legal_actions: a 1D bool numpy.array mask for all actions,
            where `1` represents legal move and `0` represents illegal move.
        rng: a distinct random generator per tree.
        eps: epsilon constant to weight the priors vs. dirichlet noise.
        alpha: parameter of the dirichlet noise distribution.

    Raises:
        ValueError:
            if input argument `node` is not expanded.
            if input argument `eps` or `alpha` is not float type
                or not in the range of [0.0, 1.0].
    """

    if not isinstance(node, Node) or not node.is_expanded:
        raise ValueError('Expect `node` to be expanded')
    if not isinstance(eps, float) or not 0.0 <= eps <= 1.0:
        raise ValueError(f'Expect `eps` to be a float in the range [0.0, 1.0], got {eps}')
    if not isinstance(alpha, float) or not 0.0 <= alpha <= 1.0:
        raise ValueError(f'Expect `alpha` to be a float in the range [0.0, 1.0], got {alpha}')

    # OpenSpiel MCTSBot._apply_tree_policy draws on legal edges only, keeping the full mass.
    noise = np.zeros_like(node.child_P)
    noise[legal_actions] = rng.dirichlet(np.full(np.count_nonzero(legal_actions), alpha))

    node.child_P = node.child_P * (1 - eps) + noise * eps


def generate_search_policy(child_N: np.ndarray, temperature: float, legal_actions: np.ndarray) -> np.ndarray:
    """Returns a policy action probabilities after MCTS search,
    proportional to its exponentialted visit count.

    Args:
        child_N: the visit number of the children nodes from the root node of the search tree.
        temperature: a parameter controls the level of exploration.
        legal_actions: a 1D bool numpy.array mask for all actions,
            where `1` represents legal move and `0` represents illegal move.

    Returns:
        a 1D numpy.array contains the action probabilities after MCTS search.

    Raises:
        ValueError:
            if input argument `temperature` is not float type or not in range (0.0, 1.0].
    """
    if not isinstance(temperature, float) or not 0 < temperature <= 1.0:
        raise ValueError(f'Expect `temperature` to be float type in the range (0.0, 1.0], got {temperature}')

    child_N = legal_actions * child_N

    if temperature > 0.0:
        # Simple hack to avoid overflow when call np.power over large numbers
        exp = max(1.0, min(5.0, 1.0 / temperature))
        child_N = np.power(child_N, exp)

    assert np.all(child_N >= 0) and not np.any(np.isnan(child_N))
    pi_probs = child_N
    sums = np.sum(pi_probs)
    if sums > 0:
        pi_probs /= sums

    return pi_probs
