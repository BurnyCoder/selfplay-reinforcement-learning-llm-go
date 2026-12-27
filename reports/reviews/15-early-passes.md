# How often does the player pass while a placement remains legal?

**Exploratory analysis specified 27 December 2026 at 05:16 UTC.** I saw the [self-play outcomes](../experiments/dev-pilot-post-A-02/values.md), the first tactical batch of the starting player and live moves against classical search. No trained checkpoint has played a match. The [plan](../plan.md) calls for checking early passes and game lengths. The definitions below refine that request after seeing self-play. They do not affect any [registered score, decision or opponent](../preregistration.md#matches-and-leakage).

## Predictions

If the trained policy transfers its short self-play pattern to the fixed opponents, it may pass early more often as White than as Black. White receives [komi](../../protocol/study.toml), points added before deciding the winner. If short games also require a cooperating opponent, games can remain long even when the learner passes repeatedly. More passes need not improve the match score. The fixed opponents and openings cannot identify an effect of komi.

## Measurement

For each mode, checkpoint and opponent, start counting immediately after the fixed opening. Record all turns through the second consecutive pass. Report the mean continuation length in individual moves by either side. An early decision lies among the first ten of those moves, using the same window length as the [opening diagnostic](05-search-diagnostics.md). It starts later because the players inherit an opening. A game can end before that many moves. Count the decisions actually available to Qwen.

Show the number of passes over the number of Qwen decisions with at least one legal placement. Report this fraction for the early window and for all moves, separately as Black and White. Identify passes with no choice separately. A [Tromp–Taylor pass](https://tromp.github.io/go.html) can end the game. A pass in this table is neither an invalid output converted by a [guard](../literature-review.md) nor necessarily an error. The [winning-pass intervention](10-development-values.md) asks a different question about particular terminal choices.

All ratios count decisions. Long games contribute more decisions. Two colors of the same opening, the same checkpoint against different opponents and repeated decisions in a game are dependent. Report all scheduled rows, including the narrower first-block panel where available. Do not select a checkpoint using this table. No confidence interval over moves or additional success test is warranted.

## Verification

The [match replay](../../src/go_study/paired_play.py) counts only actions by the evaluated player. It reads the legal mask after the [referee check](../../src/go_study/evaluation.py) and retains the original games and scores. The [tests](../../tests/test_paired_play.py) distinguish the last decision inside the window, optional and forced passes, the two sides, and shorter or missing groups. I also recomputed the counts from turn parity and the move list on the initial tactical and UCT batches and checked agreement. [Full test results](../../results/checks/match-duration-tests.json).
