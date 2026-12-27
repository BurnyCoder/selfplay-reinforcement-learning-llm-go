# How dependent is the reported score on these particular openings?

**27 December 2026 · exploratory.** I added this check after the [original pilot comparison](../experiments/head-to-head/experiment.md) and before any [follow-up match](17-recovery-matches.md). It cannot change which player is repeated or the criterion for a majority. The [registered evaluation](../preregistration.md) resamples complete training-seed pairs for the secondary contrasts. The question here is narrower.

## Unit and calculation

Each [opening](../../src/go_study/openings.py) contributes a Black and a White game under each inference mode. To examine sensitivity to the mix of openings, sample **whole openings** with replacement within each opening length. Keep the number of openings at each length fixed. Use the same sampled indices for both colors and both modes, following the [paired bootstrap convention](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) and the [stratification convention in R](https://stat.ethz.ch/R-manual/R-devel/library/boot/html/boot.html).

Compute the trained player's point total for both colors together in units of half a point. Divide by the maximum possible total to get the score, expressed as a percentage. For the mode difference subtract direct points from searched points **for the same opening** before summing. The resulting difference concerns the effect of switching the search setting on *both* players.

The [script](../../src/go_study/opening_sensitivity.py) starts with one way to obtain a sum of zero. For each draw, it adds every possible opening contribution in that length group to every current sum, carrying the exact number of ways to reach each new sum. Integer multiplicities preserve ties. Read off the first scores reaching cumulative probabilities of 2.5% and 97.5%. The [test](../../tests/test_opening_sensitivity.py) checks this calculation against enumeration and verifies that opposing color outcomes do not inflate variation when points per pair are constant.

## Limits

The reported range is a description of reweighting the observed openings, conditional on the saved results. It cannot cover a change in network, seed, opponent, batching or opening generator. A sample containing only losses gives a single bootstrap value because a resampling scheme cannot invent a success. This is **not** evidence for a known zero win probability on other positions. In particular, openings come from a fixed bank with exclusions, all games share weights, and [batch composition](13-batch-timing.md) can affect numerical results. We do not report population significance or independence of the individual games. Test the first qualifying player on [new openings](17-recovery-matches.md) and preserve all results.
