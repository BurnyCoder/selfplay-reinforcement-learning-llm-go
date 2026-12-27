# What did search change in dev-pilot-post-A-02?

[Exploratory plan and derivation](../../reviews/05-search-diagnostics.md) · [Counts](../../../results/search/dev-pilot-post-A-02.json) · [Run](experiment.md) · [Replay instructions](../../../docs/audit.md#replay-a-search-without-loading-qwen)

In the last block of dev-pilot-post-A-02, 1,065/1,440 opening decisions with alternatives put all 16 visits on the first move explored. The second traversal repeated that move 1,439/1,440 times with the recorded value term and 1,435/1,440 times with that term set to zero. Removing it prevented 4 repeats and introduced 0. This exploratory replay measures search behavior. It cannot establish a change in playing strength.

## Did the search try a different move?

We compare 16 PUCT traversals against the first traversal at that same root. Opening means up to the first 10 moves of each training game, including passes. Selected means positions actually used for gradient updates. Both subsets overlap with all moves and can overlap each other. Expert targets are excluded.

N counts decisions with at least two legal actions. All means and fractions use N. Forced choices are listed separately. Legal and visited count distinct moves on average. Same target means every visit went to the first edge. Other mass is the mean total variation distance from the one-visit target. Other move compares the actual sampled action to the first edge. Terminal traversals include forced positions and can count several paths ending during the same search.

| Block | Subset | N | Forced | Legal | Visited | Same target | Other mass | Other move | Terminal traversals |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | all | 4,252 | 6 | 31.99 | 1.22 | 3,530 (83.0%) | 8.18% | 333 (7.8%) | 7,001 |
| 1 | opening | 320 | 0 | 77.60 | 1.00 | 320 (100.0%) | 0.00% | 0 (0.0%) | 0 |
| 1 | selected | 3,068 | 4 | 32.03 | 1.22 | 2,559 (83.4%) | 7.88% | 241 (7.9%) | 4,976 |
| 2 | all | 4,386 | 0 | 40.78 | 1.59 | 2,394 (54.6%) | 21.47% | 974 (22.2%) | 15,006 |
| 2 | opening | 480 | 0 | 77.56 | 1.24 | 367 (76.5%) | 2.45% | 12 (2.5%) | 311 |
| 2 | selected | 3,072 | 0 | 40.43 | 1.57 | 1,691 (55.0%) | 21.34% | 689 (22.4%) | 10,685 |
| 3 | all | 3,467 | 0 | 47.64 | 2.04 | 65 (1.9%) | 48.78% | 1,693 (48.8%) | 5,434 |
| 3 | opening | 480 | 0 | 77.53 | 2.06 | 0 (0.0%) | 45.38% | 223 (46.5%) | 0 |
| 3 | selected | 3,072 | 0 | 47.77 | 2.05 | 57 (1.9%) | 48.92% | 1,504 (49.0%) | 4,791 |
| 4 | all | 3,140 | 0 | 59.84 | 2.10 | 60 (1.9%) | 48.39% | 1,493 (47.5%) | 7,520 |
| 4 | opening | 640 | 0 | 77.61 | 2.06 | 0 (0.0%) | 39.91% | 264 (41.2%) | 3 |
| 4 | selected | 3,072 | 0 | 59.87 | 2.10 | 56 (1.8%) | 48.35% | 1,460 (47.5%) | 7,318 |
| 5 | all | 3,179 | 0 | 67.89 | 1.87 | 563 (17.7%) | 45.46% | 1,454 (45.7%) | 9,506 |
| 5 | opening | 955 | 0 | 77.78 | 1.73 | 297 (31.1%) | 37.01% | 356 (37.3%) | 47 |
| 5 | selected | 3,072 | 0 | 67.92 | 1.87 | 545 (17.7%) | 45.45% | 1,404 (45.7%) | 9,132 |
| 6 | all | 3,235 | 0 | 69.82 | 1.71 | 1,060 (32.8%) | 43.70% | 1,398 (43.2%) | 12,606 |
| 6 | opening | 1,120 | 0 | 77.76 | 1.62 | 441 (39.4%) | 43.62% | 479 (42.8%) | 22 |
| 6 | selected | 3,072 | 0 | 69.84 | 1.71 | 1,015 (33.0%) | 43.43% | 1,324 (43.1%) | 12,009 |
| 7 | all | 3,334 | 0 | 73.25 | 1.59 | 1,444 (43.3%) | 23.13% | 749 (22.5%) | 10,978 |
| 7 | opening | 1,280 | 0 | 78.68 | 1.11 | 1,146 (89.5%) | 5.77% | 73 (5.7%) | 1 |
| 7 | selected | 3,072 | 0 | 73.24 | 1.59 | 1,333 (43.4%) | 22.99% | 684 (22.3%) | 10,150 |
| 8 | all | 3,265 | 0 | 72.88 | 1.76 | 823 (25.2%) | 25.19% | 809 (24.8%) | 12,613 |
| 8 | opening | 1,280 | 0 | 78.40 | 1.66 | 435 (34.0%) | 13.68% | 175 (13.7%) | 14 |
| 8 | selected | 3,072 | 0 | 72.89 | 1.76 | 771 (25.1%) | 25.25% | 757 (24.6%) | 11,789 |
| 9 | all | 3,081 | 0 | 73.05 | 1.55 | 1,423 (46.2%) | 17.80% | 568 (18.4%) | 12,812 |
| 9 | opening | 1,279 | 0 | 78.22 | 1.59 | 519 (40.6%) | 17.51% | 240 (18.8%) | 119 |
| 9 | selected | 3,072 | 0 | 73.05 | 1.55 | 1,419 (46.2%) | 17.78% | 565 (18.4%) | 12,798 |
| 10 | all | 3,148 | 0 | 72.94 | 1.45 | 1,726 (54.8%) | 13.86% | 429 (13.6%) | 14,502 |
| 10 | opening | 1,280 | 0 | 78.22 | 1.42 | 742 (58.0%) | 17.65% | 212 (16.6%) | 153 |
| 10 | selected | 3,072 | 0 | 72.95 | 1.45 | 1,685 (54.9%) | 13.88% | 420 (13.7%) | 14,149 |
| 11 | all | 3,098 | 0 | 72.98 | 1.66 | 1,099 (35.5%) | 15.64% | 476 (15.4%) | 13,224 |
| 11 | opening | 1,280 | 0 | 78.13 | 1.65 | 455 (35.5%) | 21.39% | 257 (20.1%) | 22 |
| 11 | selected | 3,072 | 0 | 72.98 | 1.66 | 1,088 (35.4%) | 15.66% | 473 (15.4%) | 13,140 |
| 12 | all | 3,089 | 0 | 72.97 | 1.63 | 1,154 (37.4%) | 16.22% | 508 (16.4%) | 13,578 |
| 12 | opening | 1,280 | 0 | 77.99 | 1.71 | 378 (29.5%) | 20.02% | 273 (21.3%) | 6 |
| 12 | selected | 3,072 | 0 | 72.97 | 1.63 | 1,145 (37.3%) | 16.25% | 505 (16.4%) | 13,505 |
| 13 | all | 3,156 | 0 | 72.65 | 1.57 | 1,362 (43.2%) | 15.88% | 494 (15.7%) | 13,196 |
| 13 | opening | 1,280 | 0 | 77.92 | 1.70 | 394 (30.8%) | 19.01% | 249 (19.5%) | 33 |
| 13 | selected | 3,072 | 0 | 72.66 | 1.57 | 1,333 (43.4%) | 15.81% | 478 (15.6%) | 12,852 |
| 14 | all | 3,408 | 0 | 72.92 | 1.39 | 2,066 (60.6%) | 13.66% | 488 (14.3%) | 14,453 |
| 14 | opening | 1,440 | 0 | 77.79 | 1.31 | 992 (68.9%) | 14.74% | 214 (14.9%) | 45 |
| 14 | selected | 3,072 | 0 | 72.88 | 1.39 | 1,872 (60.9%) | 13.42% | 429 (14.0%) | 13,217 |
| 15 | all | 3,406 | 0 | 72.72 | 1.45 | 1,885 (55.3%) | 10.29% | 374 (11.0%) | 15,031 |
| 15 | opening | 1,440 | 0 | 77.58 | 1.37 | 912 (63.3%) | 6.12% | 102 (7.1%) | 290 |
| 15 | selected | 3,072 | 0 | 72.71 | 1.45 | 1,701 (55.4%) | 10.27% | 329 (10.7%) | 13,591 |
| 16 | all | 3,405 | 0 | 72.84 | 1.32 | 2,328 (68.4%) | 8.32% | 250 (7.3%) | 16,518 |
| 16 | opening | 1,440 | 0 | 77.52 | 1.26 | 1,065 (74.0%) | 5.80% | 73 (5.1%) | 1,016 |
| 16 | selected | 3,072 | 0 | 72.85 | 1.32 | 2,095 (68.2%) | 8.39% | 231 (7.5%) | 14,870 |

## How did the backed-up value affect the second traversal?

![Opening search by block](../../../docs/assets/search-dev-pilot-post-A-02.png)

The observed and modified choices share the same position, noisy prior, first move, visit penalty and tie stream. A repeat visits that move again. We remove the scaled action value for this choice only. Lost and new repeats show both directions of change. Min legal includes every opening decision. Batches counts replayed actor calls. The remaining columns use N as above.

The value v predicts the outcome for the current player. The first return q expresses the leaf value from that player's perspective. Max prior is the average probability of the most likely legal action after adding exploration noise.

| Block | N | Min legal | Batches | Mean v | Max prior | q > v | Repeats | Without value | Lost | New |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 320 | 73 | 340 | -0.0983 | 6.15% | 320 | 320 | 36 | 284 | 0 |
| 2 | 480 | 73 | 510 | -0.0494 | 6.44% | 480 | 480 | 63 | 417 | 0 |
| 3 | 480 | 73 | 510 | +0.1030 | 6.32% | 0 | 48 | 48 | 0 | 0 |
| 4 | 640 | 73 | 680 | +0.0903 | 7.29% | 0 | 113 | 113 | 0 | 0 |
| 5 | 955 | 73 | 1,020 | -0.0020 | 14.04% | 454 | 502 | 173 | 329 | 0 |
| 6 | 1,120 | 73 | 1,190 | +0.0009 | 26.71% | 376 | 910 | 784 | 126 | 0 |
| 7 | 1,280 | 75 | 1,360 | -0.0415 | 37.79% | 1,267 | 1,273 | 1,087 | 186 | 0 |
| 8 | 1,280 | 73 | 1,360 | +0.0932 | 63.06% | 14 | 1,143 | 1,141 | 2 | 0 |
| 9 | 1,279 | 73 | 1,360 | -0.0149 | 63.52% | 493 | 1,255 | 1,205 | 50 | 0 |
| 10 | 1,280 | 73 | 1,360 | -0.1793 | 61.34% | 1,192 | 1,276 | 1,233 | 43 | 0 |
| 11 | 1,280 | 73 | 1,360 | +0.1215 | 62.82% | 73 | 1,127 | 1,112 | 15 | 0 |
| 12 | 1,280 | 73 | 1,360 | +0.1069 | 61.47% | 184 | 1,112 | 1,103 | 9 | 0 |
| 13 | 1,280 | 73 | 1,360 | +0.0693 | 60.03% | 72 | 1,241 | 1,239 | 2 | 0 |
| 14 | 1,440 | 73 | 1,530 | -0.0895 | 56.21% | 1,342 | 1,435 | 1,393 | 42 | 0 |
| 15 | 1,440 | 73 | 1,530 | -0.0629 | 66.77% | 893 | 1,433 | 1,301 | 132 | 0 |
| 16 | 1,440 | 73 | 1,529 | -0.2315 | 70.31% | 1,418 | 1,439 | 1,435 | 4 | 0 |

## Limits

Moves within a game are dependent. The counts describe these exact trajectories. Concentration on one root move can coexist with deeper exploration. Changing the second choice does not tell us what the next leaf would have returned, what later visits would have done or whether that alternative would have won. The [registered match test](../../preregistration.md) stays separate.
