# What did search change in dev-timing9-post-A-01?

[Exploratory plan and derivation](../../reviews/05-search-diagnostics.md) · [Counts](../../../results/search/dev-timing9-post-A-01.json) · [Run](experiment.md) · [Replay instructions](../../../docs/audit.md#replay-a-search-without-loading-qwen)

In the last block of dev-timing9-post-A-01, 160/160 opening decisions with alternatives put all 16 visits on the first move explored. The second traversal repeated that move 160/160 times with the recorded value term and 19/160 times with that term set to zero. Removing it prevented 141 repeats and introduced 0. This exploratory replay measures search behavior. It cannot establish a change in playing strength.

## Did the search try a different move?

We compare 16 PUCT traversals against the first traversal at that same root. Opening means up to the first 10 moves of each training game, including passes. Selected means positions actually used for gradient updates. Both subsets overlap with all moves and can overlap each other. Expert targets are excluded.

N counts decisions with at least two legal actions. All means and fractions use N. Forced choices are listed separately. Legal and visited count distinct moves on average. Same target means every visit went to the first edge. Other mass is the mean total variation distance from the one-visit target. Other move compares the actual sampled action to the first edge. Terminal traversals include forced positions and can count several paths ending during the same search.

| Block | Subset | N | Forced | Legal | Visited | Same target | Other mass | Other move | Terminal traversals |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | all | 2,116 | 3 | 31.84 | 2.52 | 5 (0.2%) | 52.29% | 1,116 (52.7%) | 3,172 |
| 1 | opening | 160 | 0 | 77.55 | 2.11 | 0 (0.0%) | 42.54% | 70 (43.8%) | 124 |
| 1 | selected | 2,109 | 3 | 31.85 | 2.52 | 5 (0.2%) | 52.27% | 1,112 (52.7%) | 3,161 |
| 2 | all | 1,588 | 0 | 38.24 | 2.35 | 5 (0.3%) | 48.84% | 773 (48.7%) | 1,070 |
| 2 | opening | 160 | 0 | 77.50 | 2.18 | 0 (0.0%) | 42.66% | 71 (44.4%) | 0 |
| 2 | selected | 1,536 | 0 | 38.23 | 2.35 | 5 (0.3%) | 48.49% | 745 (48.5%) | 1,023 |
| 3 | all | 1,614 | 0 | 38.59 | 1.13 | 1,412 (87.5%) | 7.88% | 121 (7.5%) | 3,553 |
| 3 | opening | 160 | 0 | 77.49 | 1.00 | 160 (100.0%) | 0.00% | 0 (0.0%) | 0 |
| 3 | selected | 1,600 | 0 | 38.64 | 1.13 | 1,402 (87.6%) | 7.79% | 117 (7.3%) | 3,503 |

## How did the backed-up value affect the second traversal?

![Opening search by block](../../../docs/assets/search-dev-timing9-post-A-01.png)

The observed and modified choices share the same position, noisy prior, first move, visit penalty and tie stream. A repeat visits that move again. We remove the scaled action value for this choice only. Lost and new repeats show both directions of change. Min legal includes every opening decision. Batches counts replayed actor calls. The remaining columns use N as above.

The value v predicts the outcome for the current player. The first return q expresses the leaf value from that player's perspective. Max prior is the average probability of the most likely legal action after adding exploration noise.

| Block | N | Min legal | Batches | Mean v | Max prior | q > v | Repeats | Without value | Lost | New |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 160 | 73 | 170 | +0.0986 | 6.23% | 0 | 17 | 17 | 0 | 0 |
| 2 | 160 | 73 | 170 | +0.1834 | 6.47% | 0 | 17 | 17 | 0 | 0 |
| 3 | 160 | 72 | 170 | -0.2800 | 7.71% | 160 | 160 | 19 | 141 | 0 |

## Limits

Moves within a game are dependent. The counts describe these exact trajectories. Concentration on one root move can coexist with deeper exploration. Changing the second choice does not tell us what the next leaf would have returned, what later visits would have done or whether that alternative would have won. The [registered match test](../../preregistration.md) stays separate.
