# Can the pilot predict the result of its own games?

**Exploratory, specified 27 December 2026 at 00:53 UTC.** I saw the opening visit counts, raw opening value means, game counts, training losses and checkpoint interruption through block three of the post-trained pilot. The [opening replay](05-search-diagnostics.md) led me to ask what those values predict. I have yet to compute the errors below or observe opponent scores. This check uses the retained pilot only. It cannot change the [registered test](../preregistration.md#decision-and-uncertainty), weights, search parameters or stopping decisions.

## Predictions and alternatives

If the actor has learned to predict game outcomes, its errors could fall below the errors of a predictor that always returns zero. An advantage over zero could also come from predicting that one color usually wins. I will therefore compare to the best single Black outcome estimate for each block, fitted with hindsight. Failing to beat that reference leaves the benefit beyond color unresolved. Winning against it means the observed reduction in squared error cannot be achieved on these games by any single signed color constant. Neither result measures playing strength.

Compare each recorded network prediction $v$ with the final mean at the root of that same search. Search could reduce errors by looking ahead or increase them by averaging biased predictions at later states. [Silver et al. (2016), Fig. 2b and discussion](https://deepmind-media.storage.googleapis.com/alphago/AlphaGoNaturePaper.pdf#page=2) compare prediction errors at different stages and [discuss within-game dependence](https://deepmind-media.storage.googleapis.com/alphago/AlphaGoNaturePaper.pdf#page=3). Their positions and rollout policies differ from ours. Here the actor generated its own games with exploration. The [AlphaZero loss](https://arxiv.org/pdf/1712.01815#page=3) uses squared error against the signed game result.

## Calculation

Use the [complete game records](../../src/go_study/rollout.py) for every consecutive saved block of `dev-pilot-post-A-02`, including surplus games and unselected positions. At each position let $t$ be $+1$ for Black to play and $-1$ for White. Let $w$ be the final outcome for Black, with a draw scored zero. The outcome for the mover is $z=tw$. A signed value estimates the expected result, or win probability minus loss probability. It need not equal a win probability.

With visit counts $N_a$ and unscaled edge means $Q_a$ from the mover's perspective, reconstruct

$$b=\frac{v+\sum_a N_aQ_a}{1+\sum_a N_a}.$$

This is the [root mean used by this implementation](../../src/go_study/search.py) after search, including one initial prediction. The [Mctx backup](https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/search.py#L240-L266) also accumulates a node value starting with the initial estimate. The visit-weighted means are distinct from the scaled scores used to choose edges. Neither $b$ nor $v$ replaces the terminal reward used to train the value head.

Compute $(z-a)^2$ for $a=v,b,0$ and $t\bar w$ where $\bar w$ is the block average of Black's results. Average over moves in each game, then equally over games in each block. This prevents a long game from dominating. Since $t^2=1$, the error of a signed constant $tc$ is $(w-c)^2$. Its average equals the error at $\bar w$ plus $(c-\bar w)^2$. The hindsight reference sees the outcomes, so it is an explanatory bound on this sample, unavailable for prospective play. The zero reference has mean error equal to the fraction of games with a decisive result.

Show all moves and the first moves of each game separately. Use the [same opening cutoff](../../src/go_study/root_visits.py) as the visit analysis, truncating to the game length. Include forced passes and short games. The opening subset reduces the influence of terminal continuations found late in search. Verify the replay, player signs, legal masks, visit counts, value ranges and source digests. Cross-check the reconstructed mean against a search that backs up returns incrementally.

## Limits

Predictions are made before updates on the block. The weights and the distribution of positions can both change across blocks. Repeated openings, within-game dependence, feedback from the policy to the observed outcomes and the [restart](08-recovery.md) all limit interpretation. These errors differ from training loss measured on a shuffled sample during optimization. Keep every block, with no hypothesis test on the individual moves, no generalization claim and no cherry-picking the best block.

## Follow-up after inspecting the first three blocks · 00:57 UTC

A large change in drawn games prompted a rules check. I saw the margins, samples of drawn boards and a count of distinct drawn endings. To distinguish an artifact of scoring from choices near termination, inspect every decision after a pass. A second consecutive pass would end play under [Tromp–Taylor rules 8–10](https://tromp.github.io/go.html) with the study's board size and komi. Classify that hypothetical result for the player to move. Count opportunities, forced passes, searches that visited pass, and pass actions actually sampled. Verify that every visited terminal edge has exactly the signed result of ending immediately. Recheck each final area score independently with [sgfmill](https://mjw.woodcraft.me.uk/sgfmill/doc/1.1.1/boards.html#sgfmill.boards.Board.area_score). Count distinct final draw boards by exact occupancy, without symmetry reduction.

A recorded draw or loss with legal moves available need not be a mistake. Better play on the alternatives remains unknown. Opportunity counts condition on positions the actors chose to reach. They do not measure the effect of replacing a pass with another move or the skill of an opponent.

## One change per game · 00:59 UTC

**Added after observing the first [pass opportunity counts](../../results/checks/pilot-values.json).** A winning second pass often had no visits. The same game can contain many such decisions. The following replay counts each game once.

Consider a player that always takes a guaranteed winning second pass before making any other decision. [OpenSpiel's search implementation](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/python/algorithms/mcts.py#L135-L151) also gives priority to proven wins. Here the exact rules identify one immediately terminal action even when it was never visited. We make no attempt to prove nonterminal moves.

For each self-play game, intervene for both colors. Use the earliest point when a second pass wins for the current player. Stop there and verify that hypothetical terminal score independently. Count games with no opportunity, the win already taken, a delayed win by the same side, a draw changed to a win, or a loss changed to a win. Outcomes are relative to the mover at that first opportunity. Show the first missed win in chronological order whether or not its game changed result.

For the later post-trained pilot matches, restrict the same change to the Qwen player. Keep all openings, opponents, starts, final players and search modes. This asks how many points the recorded trajectories left available under this simple rule. A game stops at the first qualifying opportunity. No later move needs to be simulated. The inference assumes that decisions on the unchanged prefix stay fixed, including for other games in the same model batch. The replay cannot measure behavior after retraining or changing the opponent. No official score or training rule changes.
