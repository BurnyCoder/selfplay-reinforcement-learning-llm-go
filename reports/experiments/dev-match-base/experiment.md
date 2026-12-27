# Base, first block against its starting player

With search the trained player scored 11/32 points (34.38%, wins / draws / losses = 11 / 0 / 21). Without search the trained player scored 1/32 points (3.12%, wins / draws / losses = 1 / 0 / 31). The initial checkpoint scored higher in both modes. This comparison uses one development seed.

![Every paired game from the trained side](../../../docs/assets/dev-match-base.png)

Each game uses the same two [checkpoint exports](../dev-control-base-A-03/experiment.md). Both players get 16 search traversals per turn or both play directly. Each opening is played twice per mode, swapping colors. One win earns a point and a draw earns half. All columns score the trained checkpoint. [Exploratory design](../../reviews/17-recovery-matches.md) · [Reproduction](../../../docs/audit.md#follow-up-games) · [Raw scores](../../../results/challenges/dev-match-base.json). [Complete game archive](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/resolve/main/runs/dev-control-base-A-03/dev-match-base.jsonl.zst). Training through this export used 48 optimizer updates.

| Mode | Black points | White points | Total | Score | After overlap exclusion |
|---|---:|---:|---:|---:|---:|
| Search | 3/16 | 8/16 | 11/32 | 34.38% | 11/32 |
| Direct | 0/16 | 1/16 | 1/32 | 3.12% | 1/32 |

16 of 16 opening families remain after exclusion. The main scores retain every game. W, D and L denote win, draw and loss for the trained player.

| Opening | Initial moves | Search Black | Search White | Direct Black | Direct White |
|---|---|---|---|---|---|
| 1 | G1 B2 H2 A4 | L | W | L | L |
| 2 | D9 F6 G1 C4 | W | W | L | L |
| 3 | J4 H7 H8 J9 | W | W | L | L |
| 4 | B6 D1 C9 B7 | L | W | L | L |
| 5 | F7 F9 H8 D2 G8 G1 | L | L | L | L |
| 6 | D6 A4 E8 F6 E2 H4 | L | L | L | L |
| 7 | F3 C6 C3 H4 J3 A4 | L | W | L | L |
| 8 | D9 H6 H8 B4 J1 J9 | L | W | L | L |
| 9 | C4 H4 J2 F3 C5 J5 G3 F9 | L | L | L | L |
| 10 | E9 D8 B9 A8 A2 G3 J4 F2 | L | L | L | L |
| 11 | C7 E4 H6 E8 C6 G8 D1 F7 | L | L | L | L |
| 12 | C2 G6 A8 D7 E5 F7 J6 H2 | L | L | L | W |
| 13 | H6 E9 C4 F7 F3 G5 B1 E5 H1 D3 | W | W | L | L |
| 14 | G2 F5 J8 G3 D8 A9 H9 C9 C8 B1 | L | W | L | L |
| 15 | F2 D6 H5 G1 D1 E4 C9 F1 B5 F3 | L | L | L | L |
| 16 | D8 J3 J5 D1 A3 H9 G5 A5 J1 J2 | L | L | L | L |

## Sensitivity to the opening sample

| Trained player | Observed | Central 95% of resampled scores |
|---|---:|---:|
| Search | 34.38% | 21.88 to 46.88% |
| Direct | 3.12% | 0.00 to 9.38% |
| Search minus direct | 31.25 pp | 18.75 to 46.88 pp |

The [calculation](../../reviews/20-opening-sensitivity.md) resamples whole openings within each length, retaining both colors and modes. The difference is in percentage points (pp). Constant scores mean reweighting these openings cannot change the result. These descriptive ranges do not cover unseen positions or training seeds.

## Black on the same board

Both players had the same first opening as Black in separate games with search. The starting player chose J1 (1.64% policy probability, 14 visits, mean return -0.009). It played that move on 6/16 openings as Black. The trained player chose B3 (4.40% policy probability, 7 visits, mean return -0.479). It played that move on 16/16 openings as Black.

Each pair uses the identical history before Black acts. Prior is the probability of the played move before search. Top names a maximum-probability legal move. The value predicts the result before search. Return averages the visited continuations for the chosen move. A dash means no search. Ties counts moves sharing the highest visit count or the highest probability in direct play. A move alone cannot explain the final result. [Checks and limitations](../../reviews/23-openings.md) · [Recorded vectors](../../../results/first-moves/dev-match-base.json).

| Opening | Mode | Black | Value | Top | Played | Prior | Visits | Return | Ties |
|---:|---|---|---:|---|---|---:|---:|---:|---:|
| 1 | Search | Initial | +0.050 | J1 | J1 | 1.64% | 14 | -0.009 | 1 |
| 1 | Search | Trained | -0.435 | B3 | B3 | 4.40% | 7 | -0.479 | 1 |
| 1 | Direct | Initial | +0.050 | J1 | J1 | 1.64% | — | — | 1 |
| 1 | Direct | Trained | -0.435 | B3 | B3 | 4.40% | — | — | 1 |
| 2 | Search | Initial | +0.056 | G6 | G6 | 1.68% | 15 | -0.004 | 1 |
| 2 | Search | Trained | -0.433 | B3 | B3 | 4.02% | 13 | -0.489 | 1 |
| 2 | Direct | Initial | +0.056 | G6 | G6 | 1.68% | — | — | 1 |
| 2 | Direct | Trained | -0.433 | B3 | B3 | 4.02% | — | — | 1 |
| 3 | Search | Initial | +0.063 | J1 | G6 | 1.64% | 15 | -0.003 | 1 |
| 3 | Search | Trained | -0.369 | B3 | B3 | 4.05% | 15 | -0.471 | 1 |
| 3 | Direct | Initial | +0.063 | J1 | J1 | 1.69% | — | — | 1 |
| 3 | Direct | Trained | -0.369 | B3 | B3 | 4.05% | — | — | 1 |
| 4 | Search | Initial | +0.051 | G6 | J1 | 1.67% | 15 | -0.003 | 1 |
| 4 | Search | Trained | -0.460 | B3 | B3 | 3.97% | 11 | -0.456 | 1 |
| 4 | Direct | Initial | +0.051 | G6 | G6 | 1.68% | — | — | 1 |
| 4 | Direct | Trained | -0.460 | B3 | B3 | 3.97% | — | — | 1 |
| 5 | Search | Initial | +0.053 | J1 | G6 | 1.68% | 15 | -0.004 | 1 |
| 5 | Search | Trained | -0.387 | B3 | B3 | 4.00% | 12 | -0.412 | 1 |
| 5 | Direct | Initial | +0.053 | J1 | J1 | 1.71% | — | — | 1 |
| 5 | Direct | Trained | -0.387 | B3 | B3 | 4.00% | — | — | 1 |
| 6 | Search | Initial | +0.064 | J1 | J1 | 1.72% | 15 | -0.004 | 1 |
| 6 | Search | Trained | -0.459 | B3 | B3 | 3.97% | 15 | -0.499 | 1 |
| 6 | Direct | Initial | +0.064 | J1 | J1 | 1.72% | — | — | 1 |
| 6 | Direct | Trained | -0.459 | B3 | B3 | 3.97% | — | — | 1 |
| 7 | Search | Initial | +0.058 | J1 | G6 | 1.68% | 15 | -0.002 | 1 |
| 7 | Search | Trained | -0.449 | B3 | B3 | 4.69% | 15 | -0.477 | 1 |
| 7 | Direct | Initial | +0.058 | J1 | J1 | 1.68% | — | — | 1 |
| 7 | Direct | Trained | -0.449 | B3 | B3 | 4.69% | — | — | 1 |
| 8 | Search | Initial | +0.062 | G6 | G6 | 1.71% | 15 | -0.002 | 1 |
| 8 | Search | Trained | -0.459 | B3 | B3 | 3.88% | 15 | -0.486 | 1 |
| 8 | Direct | Initial | +0.062 | G6 | G6 | 1.71% | — | — | 1 |
| 8 | Direct | Trained | -0.459 | B3 | B3 | 3.88% | — | — | 1 |
| 9 | Search | Initial | +0.051 | J1 | J1 | 1.76% | 15 | -0.005 | 1 |
| 9 | Search | Trained | -0.396 | B3 | B3 | 4.17% | 15 | -0.452 | 1 |
| 9 | Direct | Initial | +0.051 | J1 | J1 | 1.76% | — | — | 1 |
| 9 | Direct | Trained | -0.396 | B3 | B3 | 4.17% | — | — | 1 |
| 10 | Search | Initial | +0.058 | J1 | J1 | 1.74% | 15 | -0.003 | 1 |
| 10 | Search | Trained | -0.310 | B3 | B3 | 4.49% | 10 | -0.381 | 1 |
| 10 | Direct | Initial | +0.058 | J1 | J1 | 1.74% | — | — | 1 |
| 10 | Direct | Trained | -0.310 | B3 | B3 | 4.49% | — | — | 1 |
| 11 | Search | Initial | +0.061 | J1 | G6 | 1.72% | 15 | -0.002 | 1 |
| 11 | Search | Trained | -0.433 | B3 | B3 | 4.70% | 15 | -0.483 | 1 |
| 11 | Direct | Initial | +0.061 | J1 | J1 | 1.75% | — | — | 1 |
| 11 | Direct | Trained | -0.433 | B3 | B3 | 4.70% | — | — | 1 |
| 12 | Search | Initial | +0.056 | J1 | J1 | 1.75% | 15 | -0.003 | 1 |
| 12 | Search | Trained | -0.435 | B3 | B3 | 3.87% | 15 | -0.459 | 1 |
| 12 | Direct | Initial | +0.056 | J1 | J1 | 1.75% | — | — | 1 |
| 12 | Direct | Trained | -0.435 | B3 | B3 | 3.87% | — | — | 1 |
| 13 | Search | Initial | +0.062 | G6 | G6 | 1.80% | 15 | -0.003 | 1 |
| 13 | Search | Trained | -0.477 | B3 | B3 | 4.17% | 15 | -0.462 | 1 |
| 13 | Direct | Initial | +0.062 | G6 | G6 | 1.80% | — | — | 1 |
| 13 | Direct | Trained | -0.477 | B3 | B3 | 4.17% | — | — | 1 |
| 14 | Search | Initial | +0.072 | G6 | G6 | 1.82% | 14 | -0.006 | 1 |
| 14 | Search | Trained | -0.488 | B3 | B3 | 4.66% | 15 | -0.492 | 1 |
| 14 | Direct | Initial | +0.072 | G6 | G6 | 1.82% | — | — | 1 |
| 14 | Direct | Trained | -0.488 | B3 | B3 | 4.66% | — | — | 1 |
| 15 | Search | Initial | +0.068 | J1 | G6 | 1.78% | 15 | +0.001 | 1 |
| 15 | Search | Trained | -0.494 | B3 | B3 | 4.23% | 15 | -0.489 | 1 |
| 15 | Direct | Initial | +0.068 | J1 | J1 | 1.80% | — | — | 1 |
| 15 | Direct | Trained | -0.494 | B3 | B3 | 4.23% | — | — | 1 |
| 16 | Search | Initial | +0.053 | A7 | G6 | 1.77% | 15 | -0.004 | 1 |
| 16 | Search | Trained | -0.511 | B3 | B3 | 4.18% | 15 | -0.498 | 1 |
| 16 | Direct | Initial | +0.053 | A7 | A7 | 1.78% | — | — | 1 |
| 16 | Direct | Trained | -0.511 | B3 | B3 | 4.18% | — | — | 1 |
## Capture decisions

The following examples use the trained player with search. We chose the largest capture made in a win and the largest available capture left on the board when no stone was taken in a loss. We checked only the immediate board change. Taking more stones need not improve the final result. [Selection and limitations](../../reviews/26-captures.md) · [Saved outputs](../../../results/first-moves/dev-match-base.json).

**Win** · Opening 3, Black, move 247. Qwen took 79 opposing stones with E1 (79.24% prior, 15 visits, mean return -0.494). The trained player won by 71 after 634 moves.

**Loss** · Opening 16, Black, move 205. Qwen played B8 (50.26% prior, 15 visits, mean return -0.451). Playing F1 (18.47% prior, 1 visits, mean return -0.514) would have taken 48 opposing stones. The trained player lost by 83 after 260 moves.

Counts use all turns after the opening, including passes. A capture opportunity means at least one legal move removes an opposing stone. The same capture can be available on successive turns. A self-capture includes the new stone. Each player faces different positions. Longer games contribute more turns.

| Mode | Player | Turns | Captures / opportunities | Stones taken | Self-captures | Own stones removed |
|---|---|---:|---:|---:|---:|---:|
| Search | Initial | 4066 | 425/2158 | 2604 | 266 | 1040 |
| Search | Trained | 4060 | 540/2301 | 1464 | 165 | 647 |
| Direct | Initial | 12179 | 591/10882 | 6599 | 613 | 1394 |
| Direct | Trained | 12195 | 1344/5048 | 3077 | 1192 | 5394 |

## Passes after the opening

This check was added after seeing the original pilot results. It counts every pass, including a forced pass and the passes ending each game, over all moves by that player after the opening. Longer games contribute more turns. The two checkpoints reach different boards. These fractions cannot establish what caused a loss.

| Mode | Checkpoint | Black passes / turns | White passes / turns |
|---|---|---:|---:|
| Search | Initial | 42/1604 (2.6%) | 58/2462 (2.4%) |
| Search | Trained | 17/2464 (0.7%) | 18/1596 (1.1%) |
| Direct | Initial | 3482/5079 (68.6%) | 2364/7100 (33.3%) |
| Direct | Trained | 16/7116 (0.2%) | 16/5079 (0.3%) |

## Winning second passes

If either player always ended the game with a winning second pass at its first opportunity, trained points would go from 11 to 14 of 32 with search and from 1 to 31 of 32 in direct play. These are hypothetical endings of the recorded games. Neither player learned this rule.

[Post hoc design and checks](../../reviews/28-endings.md)

| Mode | Opening | Trained color | Turn | Observed points | If ended |
|---|---:|---|---:|---:|---:|
| Search | 5 | Black | 175 | 0 | 1 |
| Search | 15 | Black | 145 | 0 | 1 |
| Search | 16 | White | 90 | 0 | 1 |
| Direct | 1 | Black | 95 | 0 | 1 |
| Direct | 2 | Black | 101 | 0 | 1 |
| Direct | 3 | Black | 131 | 0 | 1 |
| Direct | 4 | Black | 91 | 0 | 1 |
| Direct | 5 | Black | 105 | 0 | 1 |
| Direct | 6 | Black | 107 | 0 | 1 |
| Direct | 7 | Black | 101 | 0 | 1 |
| Direct | 8 | Black | 101 | 0 | 1 |
| Direct | 9 | Black | 99 | 0 | 1 |
| Direct | 11 | Black | 107 | 0 | 1 |
| Direct | 12 | Black | 103 | 0 | 1 |
| Direct | 13 | Black | 97 | 0 | 1 |
| Direct | 14 | Black | 97 | 0 | 1 |
| Direct | 15 | Black | 107 | 0 | 1 |
| Direct | 16 | Black | 103 | 0 | 1 |
| Direct | 1 | White | 82 | 0 | 1 |
| Direct | 2 | White | 94 | 0 | 1 |
| Direct | 3 | White | 92 | 0 | 1 |
| Direct | 4 | White | 88 | 0 | 1 |
| Direct | 5 | White | 82 | 0 | 1 |
| Direct | 6 | White | 102 | 0 | 1 |
| Direct | 7 | White | 84 | 0 | 1 |
| Direct | 8 | White | 84 | 0 | 1 |
| Direct | 9 | White | 82 | 0 | 1 |
| Direct | 10 | White | 92 | 0 | 1 |
| Direct | 11 | White | 84 | 0 | 1 |
| Direct | 13 | White | 82 | 0 | 1 |
| Direct | 14 | White | 94 | 0 | 1 |
| Direct | 15 | White | 86 | 0 | 1 |
| Direct | 16 | White | 80 | 0 | 1 |

Last evaluation process elapsed time 83.2 min. Sampled peaks for dev-match-base on the local GPU process interval include GPU % 97, VRAM MiB 5724.2, CPU % 87.7, system RAM GiB 22.544, process GiB 2.183, GPU W 60.781. Estimated whole-GPU energy 59.3641 Wh. Electricity cost unknown without a tariff. These readings include other GPU use and exclude CPU energy. No cloud job was billed.
