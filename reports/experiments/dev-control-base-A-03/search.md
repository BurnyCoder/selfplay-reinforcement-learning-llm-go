# What did search change in dev-control-base-A-03?

[Exploratory plan and derivation](../../reviews/05-search-diagnostics.md) · [Counts](../../../results/search/dev-control-base-A-03.json) · [Run](experiment.md) · [Replay instructions](../../../docs/audit.md#replay-a-search-without-loading-qwen)

In the last block of dev-control-base-A-03, 0/320 opening decisions with alternatives put all 16 visits on the first move explored. This exploratory replay measures search behavior. It cannot establish a change in playing strength.

## Did the search try a different move?

We compare 16 PUCT traversals against the first traversal at that same root. Opening means up to the first 10 moves of each training game, including passes. Selected means positions actually used for gradient updates. Both subsets overlap with all moves and can overlap each other. Expert targets are excluded.

N counts decisions with at least two legal actions. All means and fractions use N. Forced choices are listed separately. Legal and visited count distinct moves on average. Same target means every visit went to the first edge. Other mass is the mean total variation distance from the one-visit target. Other move compares the actual sampled action to the first edge. Terminal traversals include forced positions and can count several paths ending during the same search.

| Block | Subset | N | Forced | Legal | Visited | Same target | Other mass | Other move | Terminal traversals |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | all | 6,484 | 14 | 28.00 | 2.38 | 8 (0.1%) | 50.59% | 3,295 (50.8%) | 941 |
| 1 | opening | 320 | 0 | 77.51 | 2.09 | 0 (0.0%) | 47.99% | 160 (50.0%) | 0 |
| 1 | selected | 3,063 | 9 | 28.04 | 2.39 | 4 (0.1%) | 51.30% | 1,576 (51.5%) | 441 |

## Limits

Moves within a game are dependent. The counts describe these exact trajectories. Concentration on one root move can coexist with deeper exploration. Changing the second choice does not tell us what the next leaf would have returned, what later visits would have done or whether that alternative would have won. The [registered match test](../../preregistration.md) stays separate.
