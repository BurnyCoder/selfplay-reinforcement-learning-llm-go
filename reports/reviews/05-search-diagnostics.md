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

## Second traversal intervention · 26 December 2026, 23:39 UTC

**Added after observing the above diagnostic.** The third timing block had one visited move on every early decision. The first two had more than one throughout. I also saw a change from positive mean root value estimates to negative ones. The pilot is fitting its first block. The following intervention has no bearing on the efficacy endpoint.

Use the same early positions and replay the recorded network responses that informed the actual searches. At the second traversal, hold the sampled prior, first move, visit penalty, legal moves and tie stream fixed. Set the exploitation term to zero for that selection only. This asks whether including the backed-up value changed which move the search visited next. It does not impose a new model or simulate the downstream consequences of changing later visits.

Let $v$ be the network estimate at the root and $q$ the first returned value, signed for the root player. After one traversal, the parent estimate is $(v+q)/2$. The [parent-and-sibling transform](https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/qtransforms.py#L53-L84) gives unseen actions zero. It gives the first action zero if $q\le v$, and one if $q-v$ is at least twice the normalization floor. The code preserves the small intermediate range. The exploration term is proportional to the perturbed prior, divided by two for the visited action and by one for the others.

If the backed-up score is decisive, the actual second traversal should repeat the first substantially more often than the value-free choice on the concentrated roots. Similar repeat rates would favor the alternative that the prior and visit penalty suffice. Count paired changes in both directions. Verify the factual choice by replaying the tree with two traversals, then check every full-budget search against its saved decision. Use all available early positions from the timing and main post-trained development runs. No new network calls or game outcomes are needed.

## Rechecking the observation

The [timing replay](../experiments/dev-timing9-post-A-01/search.md) reproduces the recorded full searches. Every early decision in the last timing block had alternatives. The fall in root diversity therefore persists far from forced passes. Removing the value contribution prevented most of the second visits to the original edge in that block. It prevented none in the earlier two. The [action probabilities](../../results/search/dev-timing9-post-A-01.json) summarize the noisy prior separately. Low entropy of the prior by itself cannot explain the second choice on the roots that changed.

A negative network estimate for both sides on nearby boards can yield a positive first return after reversing the sign. Parent-and-sibling scaling can then make even a small value difference decisive. The [paired replay](../../src/go_study/opening_search.py) identifies the local effect of that term under the recorded inputs. The [constant-prediction control](../../tests/test_opening_search.py) shows by construction that a player can produce this pattern with uninformative value estimates. Neither argument establishes that the real model's estimates were erroneous. That requires comparing predictions with subsequent outcomes on an appropriate sample.

The full replay shares code with the original search. It establishes consistency, and can share bugs. The independent first-choice reconstruction, closed-form second-choice calculation and [comparison with Mctx](../../tests/test_search.py) reduce this risk. The [publication tests](../../tests/test_search_report.py) reject different budgets, changed denominators, mismatched source hashes and inconsistent paired counts. See the [test inventory](../../results/checks/search-tests.json) and [public data instructions](../../docs/audit.md#replay-a-search-without-loading-qwen).

The exploratory analysis was motivated by the timing data. A separately initialized development seed offers another observation, but it does not turn the timing observation into a preregistered result. Preserve all blocks, including reversals. In particular, do not switch to a different search procedure partway through a run because of these observations.
