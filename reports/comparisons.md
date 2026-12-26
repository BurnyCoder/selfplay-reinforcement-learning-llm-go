# Do the same training seeds improve?

[Protocol](preregistration.md#decision-and-uncertainty) · [Study plan](plan.md) · [Individual runs](experiments/experiments.md) · [Exact values and missing seed IDs](../results/study.json) · [Analysis](../src/go_study/analysis.py)

## Preregistered test

A win counts one point, a draw half and a loss zero. A success means the final player gains at least 5 percentage points over its own starting score without search against the tactical bot and classical Monte Carlo tree search. The possible count spans all missing seeds failing through all succeeding. Only the Base A row receives the [exact one-sided binomial test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html) against one half. Both intervals estimate the probability of success for a fresh training seed on this fixed evaluation panel. An incomplete primary arm has no verdict.

| Arm | Successes / observed | Possible final successes | Exact 95% interval | One-sided p | Status |
|---|---:|---:|---:|---:|---|
| base-A | 0 / 0 | 0 to 18 | Pending | Pending | pending |
| post-A | 0 / 0 | 0 to 18 | Pending | — | descriptive |

## Threshold counts

Each cell counts training seeds. A seed can meet several thresholds. All gains are in percentage points before rounding. Four bots adds the uniform and eye-avoiding random opponents. The largest panel averages both KataGo settings before combining the five opponents. The additional thresholds and panels are descriptive.

Pending. No study seed has a verified before-and-after evaluation.

## Paired differences

Read each row as the first entry minus the second. Start and final compare absolute scores. A gain compares changes from each player's own starting point. For example, the final gain difference is $(L_{final}-L_{start})-(R_{final}-R_{start})$, where $L$ and $R$ are the two players. Search minus direct compares a player with itself at the same checkpoints. Other comparisons use direct play. All rows use the primary opponent pair.

B minus A compares token scores with the Go head after pure self-play. D minus C repeats that comparison with expert relabeling, and F minus E with imitation. C through F also have matched pure comparisons. The first-block column applies to these interface and expert comparisons. Every other cell without a planned or complete estimate is marked with a dash.

Values are mean differences in percentage points with descriptive [paired percentile intervals](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html). We resample complete training seed pairs 20,000 times with seed 4250211 and show 95% intervals only at the planned pair count. Few pairs limit precision. The last table appears when at least one pair is complete. These comparisons cannot change the primary verdict. [Independent implementation check](../tests/test_contrasts.py)

| Difference | Paired / planned | Start | Final | Gain after block one | Final gain |
|---|---:|---:|---:|---:|---:|
| post-A minus random-A | 0 / 8 | — | — | — | — |
| post-X minus random-X | 0 / 8 | — | — | — | — |
| post-A minus post-H | 0 / 8 | — | — | — | — |
| post-A minus post-X | 0 / 8 | — | — | — | — |
| post-B minus post-A | 0 / 8 | — | — | — | — |
| post-G minus post-A | 0 / 8 | — | — | — | — |
| post-C minus post-A | 0 / 8 | — | — | — | — |
| post-D minus post-B | 0 / 8 | — | — | — | — |
| post-E minus post-A | 0 / 8 | — | — | — | — |
| post-F minus post-B | 0 / 8 | — | — | — | — |
| post-D minus post-C | 0 / 8 | — | — | — | — |
| post-F minus post-E | 0 / 8 | — | — | — | — |
| base-A minus random-A | 0 / 8 | — | — | — | — |
| base-X minus random-X | 0 / 8 | — | — | — | — |
| base-A minus base-H | 0 / 8 | — | — | — | — |
| base-A minus base-X | 0 / 8 | — | — | — | — |
| base-B minus base-A | 0 / 8 | — | — | — | — |
| base-G minus base-A | 0 / 8 | — | — | — | — |
| base-C minus base-A | 0 / 8 | — | — | — | — |
| base-D minus base-B | 0 / 8 | — | — | — | — |
| base-E minus base-A | 0 / 8 | — | — | — | — |
| base-F minus base-B | 0 / 8 | — | — | — | — |
| base-D minus base-C | 0 / 8 | — | — | — | — |
| base-F minus base-E | 0 / 8 | — | — | — | — |
| post-A search minus direct | 0 / 18 | — | — | — | — |
| post-A minus base-A | 0 / 18 | — | — | — | — |
| base-A search minus direct | 0 / 18 | — | — | — | — |
| post-B search minus direct | 0 / 8 | — | — | — | — |
| post-B minus base-B | 0 / 8 | — | — | — | — |
| base-B search minus direct | 0 / 8 | — | — | — | — |
| post-H search minus direct | 0 / 8 | — | — | — | — |
| post-H minus base-H | 0 / 8 | — | — | — | — |
| base-H search minus direct | 0 / 8 | — | — | — | — |
| random-A search minus direct | 0 / 8 | — | — | — | — |
| post-G search minus direct | 0 / 8 | — | — | — | — |
| post-G minus base-G | 0 / 8 | — | — | — | — |
| base-G search minus direct | 0 / 8 | — | — | — | — |
| post-X search minus direct | 0 / 8 | — | — | — | — |
| post-X minus base-X | 0 / 8 | — | — | — | — |
| base-X search minus direct | 0 / 8 | — | — | — | — |
| random-X search minus direct | 0 / 8 | — | — | — | — |
| post-C search minus direct | 0 / 8 | — | — | — | — |
| post-C minus base-C | 0 / 8 | — | — | — | — |
| base-C search minus direct | 0 / 8 | — | — | — | — |
| post-D search minus direct | 0 / 8 | — | — | — | — |
| post-D minus base-D | 0 / 8 | — | — | — | — |
| base-D search minus direct | 0 / 8 | — | — | — | — |
| post-E search minus direct | 0 / 8 | — | — | — | — |
| post-E minus base-E | 0 / 8 | — | — | — | — |
| base-E search minus direct | 0 / 8 | — | — | — | — |
| post-F search minus direct | 0 / 8 | — | — | — | — |
| post-F minus base-F | 0 / 8 | — | — | — | — |
| base-F search minus direct | 0 / 8 | — | — | — | — |
