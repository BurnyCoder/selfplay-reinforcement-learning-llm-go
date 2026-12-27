# What the match comparisons will show

**27 December 2026 at 01:14 UTC.** Four post-trained pilot blocks have public self-play records. No model match has started. The [registered match plan](../preregistration.md#matches-and-leakage) fixes opponents, ordering, opening histories and score weights. This note fixes the example selection before observing the results. The [separate pass analysis](10-development-values.md#one-change-per-game--0059-utc) was motivated by development self-play.

## A common input

For every evaluated run use the first scheduled game in each mode and checkpoint. The learner is Black against the tactical opponent on the first opening. The opening has an even number of moves, so the learner acts immediately. Verify this against the [schedule](../../src/go_study/evaluation.py). Compare the same input text and legal position before and after the full training budget, with and without search. In runs with a first-block direct assessment, retain it too. Study and development openings belong to disjoint sets.

Show the actual selected move, its prior probability over legal actions, its visits when using search and the predicted result for Black. The prior is measured before exploration. In these matches exploration noise is disabled. The recorded continuation gives one outcome under play by both sides. It does not label the opening move as right or wrong. An immediate winning second pass is an exception that can be checked with the [exact scoring rule](https://tromp.github.io/go.html) on a later board.

## Match points

Each [complete game](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/python/algorithms/evaluate_bots.py) contributes a terminal utility. Here a win contributes one match point, a draw half, and a loss zero. Show each opponent setting and both colors. Use the same zero-to-100 percent axis for the initial and final checkpoints. Keep the two KataGo visit budgets visible individually. The [panel summaries](../../src/go_study/analysis.py) give the two KataGo settings together the weight of a single opponent. Use text labels and fixed order in addition to [color](https://www.w3.org/WAI/WCAG22/Understanding/use-of-color.html).

A paired difference on an opening is descriptive. Swapping the player's color does not independently retrain a model. Keep the [seed-level uncertainty analysis](../preregistration.md#decision-and-uncertainty) separate, and identify what it estimates as recommended by the [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist). The example is selected by schedule, never by result.

## Pilot replay

Count the [first winning second pass](10-development-values.md) for **Qwen only** on the main post-trained development seed. If the player would have ended a game it subsequently drew, the hypothetical change is half a point. If it later lost, the change is one point. If it won anyway, the improvement is zero. Count all games including those with no qualifying opportunity. Report by opponent, checkpoint and mode. Retain the distinct identities of changed games, including the opening index, color, move number and independently checked terminal margin. A sum of point differences across settings counts the actual schedule. It is not the weighted five-opponent score.

The replay leaves every raw match result intact. It cannot change the primary statistic, active search algorithm, training data or seed schedule.
