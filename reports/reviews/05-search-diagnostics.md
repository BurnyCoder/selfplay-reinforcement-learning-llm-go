# How often does a short search change its initial choice?

**Exploratory analysis, 26 December 2026.** The [timing game summaries](../experiments/dev-timing9-post-A-01/experiment.md#training-blocks) already showed a fall in the number of visited root actions. The post-trained pilot has started its first block. No fixed-opponent score is available. The analysis below was motivated by that timing observation. It is separate from the [registered test](../preregistration.md#decision-and-uncertainty) and will not select a checkpoint, board, seed, opponent or simulation count.

## Alternative explanations

A search might visit few moves because only a pass is legal near the end. Alternatively, its selection rule may concentrate visits even when many moves are legal. Count forced decisions separately. Show all roots with alternatives and, separately, decisions within the first moves of each game, using the longest planned opening length as the cutoff. Check the positions actually selected for training as a separate overlapping subset. A finding limited to forced positions would argue against a general lack of exploration. These are counts within real games. Moves within a game are statistically dependent.

## Counterfactual at a fixed root

For the ordinary PUCT player, replay only the first root choice under the same seed, legal mask, network prediction and Dirichlet draw. This holds the position fixed. The [first edge score](../../src/go_study/search.py) is proportional to the perturbed prior because all visits and scaled action values are zero initially. The one-simulation visit target is a point mass at that action $a_1$. Check that the full search visited $a_1$ at least once. See [Mctx's selection equation](https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/action_selection.py#L65-L82), [value transform](https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/qtransforms.py#L53-L84) and the [study's training stream](../../src/go_study/rollout.py).

For a normalized visit target $\pi$, its total variation distance from this point mass is

$$\tfrac12\sum_a|\pi(a)-\mathbf{1}[a=a_1]|=1-\pi(a_1).$$

Report the proportion with identical targets, the mean probability mass placed elsewhere and how often the sampled action differed from $a_1$. A sampled action can stay the same even if its probability changed. A search that keeps all visits on the first move can still explore many continuations beneath it. The comparison does not simulate the future games of a retrained one-simulation agent. It gives no effect estimate on playing strength.

[Danihelka et al.](https://openreview.net/pdf?id=bERaNdoegnO) motivate comparing algorithms at small simulation budgets. Their Gumbel variant uses a different target, so the one-visit calculation covers PUCT self-play only. Exclude all expert-labeled blocks. Keep the separately registered Gumbel training comparison.

## Checks

Reconstruct legal choices from the full Go histories, use the public file digests, and check the recorded visit targets, counts, sample membership, action legality, and terminal scores. Count how often a traversal stops at a terminal position using the invariant that each nonterminal leaf makes one prediction and the root makes one separate prediction. For a test with artificial logits, compare the reconstructed first edge to a fresh one-simulation search. Preserve any discrepancy for investigation.
