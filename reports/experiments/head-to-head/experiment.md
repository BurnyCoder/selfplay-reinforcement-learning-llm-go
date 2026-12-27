# Did the trained player beat its starting checkpoint?

With search on both sides, trained Qwen lost all 32 games to its starting checkpoint. Without search the trained player scored 1.5/32 points (4.69%, wins / draws / losses = 1 / 1 / 30). The initial checkpoint scored higher in both modes. This comparison uses one development seed.

![Every paired game from the trained side](../../../docs/assets/head-to-head.png)

Each game uses the same two [checkpoint exports](../dev-pilot-post-A-02/experiment.md). Both players get 16 search traversals per turn or both play directly. Each opening is played twice per mode, swapping colors. One win earns a point and a draw earns half. All columns score the trained checkpoint. [Exploratory design](../../reviews/16-head-to-head.md) · [Reproduction](../../../docs/audit.md#head-to-head) · [Raw scores](../../../results/checks/head-to-head.json).

| Mode | Black points | White points | Total | Score | After overlap exclusion |
|---|---:|---:|---:|---:|---:|
| Search | 0/16 | 0/16 | 0/32 | 0.00% | 0/32 |
| Direct | 1.5/16 | 0/16 | 1.5/32 | 4.69% | 1.5/32 |

16 of 16 opening families remain after exclusion. The main scores retain every game. W, D and L denote win, draw and loss for the trained player.

| Opening | Initial moves | Search Black | Search White | Direct Black | Direct White |
|---|---|---|---|---|---|
| 1 | G8 J8 F8 C7 | L | L | L | L |
| 2 | C1 E5 E7 A8 | L | L | L | L |
| 3 | C2 B8 E1 H5 | L | L | L | L |
| 4 | J7 C6 F2 A4 | L | L | L | L |
| 5 | C1 B3 E7 F5 D2 H2 | L | L | L | L |
| 6 | C4 G3 B7 A5 A1 C1 | L | L | L | L |
| 7 | H5 G1 E9 F8 D3 B1 | L | L | L | L |
| 8 | F8 A6 D3 D5 G2 D6 | L | L | L | L |
| 9 | B3 C7 C3 H5 C1 E5 J8 B7 | L | L | L | L |
| 10 | H6 H5 D8 G5 A4 A9 D4 E8 | L | L | L | L |
| 11 | H7 G1 A5 F5 C3 F6 E8 J6 | L | L | W | L |
| 12 | G4 E1 H8 E8 H4 J4 D6 B9 | L | L | D | L |
| 13 | H1 E4 C5 J2 F6 F4 A4 J3 E7 E2 | L | L | L | L |
| 14 | G1 E4 G5 C7 J8 D7 F4 B4 D2 H5 | L | L | L | L |
| 15 | J9 F6 B7 B9 A3 C1 E2 C3 C4 E9 | L | L | L | L |
| 16 | A7 A4 J6 D8 J2 E1 H5 B5 A8 B1 | L | L | L | L |

## Sensitivity to the opening sample

| Trained player | Observed | Central 95% of resampled scores |
|---|---:|---:|
| Search | 0.00% | Constant at 0.00% |
| Direct | 4.69% | 0.00 to 9.38% |
| Search minus direct | -4.69 pp | -9.38 to 0.00 pp |

The [calculation](../../reviews/20-opening-sensitivity.md) resamples whole openings within each length, retaining both colors and modes. The difference is in percentage points (pp). Constant scores mean reweighting these openings cannot change the result. These descriptive ranges do not cover unseen positions or training seeds.

## Black on the same board

Both players had the same first opening as Black in separate games with search. The starting player chose J1 (1.72% policy probability, 16 visits, mean return +0.003). It played that move on 16/16 openings as Black. The trained player chose H4 (89.57% policy probability, 16 visits, mean return +0.215). It played that move on 15/16 openings as Black.

Each pair uses the identical history before Black acts. Prior is the probability of the played move before search. Top names a maximum-probability legal move. The value predicts the result before search. Return averages the visited continuations for the chosen move. A dash means no search. Ties counts moves sharing the highest visit count or the highest probability in direct play. A move alone cannot explain the final result. [Checks and limitations](../../reviews/23-openings.md) · [Recorded vectors](../../../results/first-moves/dev-pair-post-A-02.json).

| Opening | Mode | Black | Value | Top | Played | Prior | Visits | Return | Ties |
|---:|---|---|---:|---|---|---:|---:|---:|---:|
| 1 | Search | Initial | -0.102 | J1 | J1 | 1.72% | 16 | +0.003 | 1 |
| 1 | Search | Trained | +0.014 | H4 | H4 | 89.57% | 16 | +0.215 | 1 |
| 1 | Direct | Initial | -0.102 | J1 | J1 | 1.72% | — | — | 1 |
| 1 | Direct | Trained | +0.014 | H4 | H4 | 89.57% | — | — | 1 |
| 2 | Search | Initial | -0.093 | J1 | J1 | 1.69% | 16 | +0.007 | 1 |
| 2 | Search | Trained | +0.006 | H4 | H4 | 96.92% | 16 | +0.379 | 1 |
| 2 | Direct | Initial | -0.093 | J1 | J1 | 1.69% | — | — | 1 |
| 2 | Direct | Trained | +0.006 | H4 | H4 | 96.92% | — | — | 1 |
| 3 | Search | Initial | -0.078 | J1 | J1 | 1.69% | 16 | +0.002 | 1 |
| 3 | Search | Trained | -0.134 | H4 | H4 | 94.08% | 16 | +0.327 | 1 |
| 3 | Direct | Initial | -0.078 | J1 | J1 | 1.69% | — | — | 1 |
| 3 | Direct | Trained | -0.134 | H4 | H4 | 94.08% | — | — | 1 |
| 4 | Search | Initial | -0.089 | J1 | J1 | 1.71% | 16 | +0.003 | 1 |
| 4 | Search | Trained | +0.049 | H4 | H4 | 84.70% | 16 | +0.116 | 1 |
| 4 | Direct | Initial | -0.089 | J1 | J1 | 1.71% | — | — | 1 |
| 4 | Direct | Trained | +0.049 | H4 | H4 | 84.70% | — | — | 1 |
| 5 | Search | Initial | -0.074 | J1 | J1 | 1.75% | 16 | +0.006 | 1 |
| 5 | Search | Trained | -0.126 | H4 | H4 | 95.38% | 16 | +0.389 | 1 |
| 5 | Direct | Initial | -0.074 | J1 | J1 | 1.75% | — | — | 1 |
| 5 | Direct | Trained | -0.126 | H4 | H4 | 95.38% | — | — | 1 |
| 6 | Search | Initial | -0.100 | J1 | J1 | 1.77% | 16 | +0.003 | 1 |
| 6 | Search | Trained | +0.302 | H4 | H4 | 83.31% | 16 | +0.349 | 1 |
| 6 | Direct | Initial | -0.100 | J1 | J1 | 1.77% | — | — | 1 |
| 6 | Direct | Trained | +0.302 | H4 | H4 | 83.31% | — | — | 1 |
| 7 | Search | Initial | -0.077 | J1 | J1 | 1.77% | 16 | +0.000 | 1 |
| 7 | Search | Trained | +0.110 | H4 | H4 | 97.59% | 16 | +0.329 | 1 |
| 7 | Direct | Initial | -0.077 | J1 | J1 | 1.77% | — | — | 1 |
| 7 | Direct | Trained | +0.110 | H4 | H4 | 97.59% | — | — | 1 |
| 8 | Search | Initial | -0.076 | J1 | J1 | 1.76% | 16 | +0.007 | 1 |
| 8 | Search | Trained | -0.042 | H4 | H4 | 92.37% | 16 | +0.140 | 1 |
| 8 | Direct | Initial | -0.076 | J1 | J1 | 1.76% | — | — | 1 |
| 8 | Direct | Trained | -0.042 | H4 | H4 | 92.37% | — | — | 1 |
| 9 | Search | Initial | -0.084 | J1 | J1 | 1.80% | 16 | +0.004 | 1 |
| 9 | Search | Trained | -0.033 | H4 | H4 | 96.70% | 16 | +0.571 | 1 |
| 9 | Direct | Initial | -0.084 | J1 | J1 | 1.80% | — | — | 1 |
| 9 | Direct | Trained | -0.033 | H4 | H4 | 96.70% | — | — | 1 |
| 10 | Search | Initial | -0.113 | J1 | J1 | 1.82% | 16 | +0.002 | 1 |
| 10 | Search | Trained | -0.085 | H4 | H4 | 93.32% | 16 | +0.196 | 1 |
| 10 | Direct | Initial | -0.113 | J1 | J1 | 1.82% | — | — | 1 |
| 10 | Direct | Trained | -0.085 | H4 | H4 | 93.32% | — | — | 1 |
| 11 | Search | Initial | -0.073 | J1 | J1 | 1.81% | 16 | +0.002 | 1 |
| 11 | Search | Trained | +0.112 | H4 | H4 | 95.87% | 16 | +0.308 | 1 |
| 11 | Direct | Initial | -0.073 | J1 | J1 | 1.81% | — | — | 1 |
| 11 | Direct | Trained | +0.112 | H4 | H4 | 95.87% | — | — | 1 |
| 12 | Search | Initial | -0.078 | J1 | J1 | 1.81% | 16 | +0.002 | 1 |
| 12 | Search | Trained | +0.307 | B5 | H5 | 20.89% | 12 | +0.371 | 1 |
| 12 | Direct | Initial | -0.078 | J1 | J1 | 1.81% | — | — | 1 |
| 12 | Direct | Trained | +0.307 | B5 | B5 | 78.82% | — | — | 1 |
| 13 | Search | Initial | -0.097 | J1 | J1 | 1.87% | 16 | +0.003 | 1 |
| 13 | Search | Trained | +0.068 | H4 | H4 | 96.17% | 16 | +0.215 | 1 |
| 13 | Direct | Initial | -0.097 | J1 | J1 | 1.87% | — | — | 1 |
| 13 | Direct | Trained | +0.068 | H4 | H4 | 96.17% | — | — | 1 |
| 14 | Search | Initial | -0.082 | J1 | J1 | 1.86% | 16 | +0.004 | 1 |
| 14 | Search | Trained | -0.162 | H4 | H4 | 93.68% | 16 | +0.201 | 1 |
| 14 | Direct | Initial | -0.082 | J1 | J1 | 1.86% | — | — | 1 |
| 14 | Direct | Trained | -0.162 | H4 | H4 | 93.68% | — | — | 1 |
| 15 | Search | Initial | -0.113 | J1 | J1 | 1.88% | 16 | +0.004 | 1 |
| 15 | Search | Trained | -0.094 | H4 | H4 | 95.65% | 16 | +0.210 | 1 |
| 15 | Direct | Initial | -0.113 | J1 | J1 | 1.88% | — | — | 1 |
| 15 | Direct | Trained | -0.094 | H4 | H4 | 95.65% | — | — | 1 |
| 16 | Search | Initial | -0.082 | J1 | J1 | 1.85% | 16 | -0.001 | 1 |
| 16 | Search | Trained | +0.161 | H4 | H4 | 62.40% | 15 | +0.666 | 1 |
| 16 | Direct | Initial | -0.082 | J1 | J1 | 1.85% | — | — | 1 |
| 16 | Direct | Trained | +0.161 | H4 | H4 | 62.40% | — | — | 1 |
## Capture decisions

The following examples use the trained player with search. We chose the largest capture made in a win and the largest available capture left on the board when no stone was taken in a loss. We checked only the immediate board change. Taking more stones need not improve the final result. [Selection and limitations](../../reviews/26-captures.md) · [Saved outputs](../../../results/first-moves/dev-pair-post-A-02.json).

**Win** · No qualifying move.

**Loss** · Opening 1, Black, move 31. Qwen played pass (64.77% prior, 16 visits, mean return -0.896). Playing D3 (0.26% prior, 0 visits, no return estimate) would have taken 1 opposing stone. The trained player lost by 8 after 42 moves.

Counts use all turns after the opening, including passes. A capture opportunity means at least one legal move removes an opposing stone. The same capture can be available on successive turns. A self-capture includes the new stone. Each player faces different positions. Longer games contribute more turns.

| Mode | Player | Turns | Captures / opportunities | Stones taken | Self-captures | Own stones removed |
|---|---|---:|---:|---:|---:|---:|
| Search | Initial | 599 | 1/137 | 1 | 0 | 0 |
| Search | Trained | 591 | 2/86 | 2 | 2 | 4 |
| Direct | Initial | 596 | 1/136 | 1 | 0 | 0 |
| Direct | Trained | 592 | 2/63 | 2 | 2 | 4 |

## Passes after the opening

This check was added after seeing the original pilot results. It counts every pass, including a forced pass and the passes ending each game, over all moves by that player after the opening. Longer games contribute more turns. The two checkpoints reach different boards. These fractions cannot establish what caused a loss.

| Mode | Checkpoint | Black passes / turns | White passes / turns |
|---|---|---:|---:|
| Search | Initial | 18/328 (5.5%) | 18/271 (6.6%) |
| Search | Trained | 45/275 (16.4%) | 245/316 (77.5%) |
| Direct | Initial | 24/335 (7.2%) | 19/261 (7.3%) |
| Direct | Trained | 42/266 (15.8%) | 274/326 (84.0%) |

## Winning second passes

If either player always ended the game with a winning second pass at its first opportunity, trained points would go from 0 to 0 of 32 with search and from 1.5 to 1.5 of 32 in direct play. These are hypothetical endings of the recorded games. Neither player learned this rule.

[Post hoc design and checks](../../reviews/28-endings.md)

No individual result changed.

Last evaluation process elapsed time 6.5 min. Sampled peaks for dev-pair-post-A-02 on the local GPU process interval include GPU % 97, VRAM MiB 3885.1, CPU % 46.8, system RAM GiB 20.756, process GiB 2.022, GPU W 60.427. Estimated whole-GPU energy 5.2878 Wh. Electricity cost unknown without a tariff. These readings include other GPU use and exclude CPU energy. No cloud job was billed.
