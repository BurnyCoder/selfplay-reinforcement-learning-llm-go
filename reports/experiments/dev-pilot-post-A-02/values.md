# Could the player anticipate a win?

Search predicted self-play outcomes with lower mean squared error than the network alone in 6 of 6 blocks over full games and 4 of 6 in the opening. A second pass would have won immediately in 529 positions. Search visited pass in 150 and the player chose it in 149. Taking the first winning second pass for either side would have changed 68 of 400 results. The player with that opportunity later drew 35 games and lost 33. This replay measures decisions in the recorded games. Playing strength requires separate matches.

[Method and timeline](../../reviews/10-development-values.md) · [Block records](../../../results/checks/pilot-values.json) · [Verify after release](../../../docs/audit.md#outcome-predictions-and-second-passes)

## Predicting the result before each move

The network predicts a signed outcome. Search averages it with the outcomes backed up from its simulations. We square the gap to the actual signed result, average within each game, then average equally across games. Smaller errors are better. The two references always predict zero or use the best constant for Black with its sign reversed for White. The latter knows all results in the block. The same references apply to both sets of moves.

![Mean squared error on all moves and the opening subset](../../../docs/assets/values.png)

| Block | Games | Black wins | White wins | Draws | Two moves | Moves | Opening moves | Zero | Color in hindsight | Network | Search | Opening network | Opening search |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 14 | 17 | 1 | 0 | 4,258 | 320 | 0.968750 | 0.959961 | 0.984532 | 0.881189 | 0.979457 | 0.969548 |
| 2 | 48 | 6 | 23 | 19 | 0 | 4,386 | 480 | 0.604167 | 0.478733 | 0.604140 | 0.503618 | 0.605161 | 0.577322 |
| 3 | 48 | 10 | 22 | 16 | 0 | 3,467 | 480 | 0.666667 | 0.604167 | 0.618369 | 0.583172 | 0.624822 | 0.617608 |
| 4 | 64 | 13 | 23 | 28 | 0 | 3,140 | 640 | 0.562500 | 0.538086 | 0.544457 | 0.533335 | 0.546409 | 0.538025 |
| 5 | 96 | 16 | 32 | 48 | 0 | 3,179 | 955 | 0.500000 | 0.472222 | 0.471209 | 0.441123 | 0.472331 | 0.473200 |
| 6 | 112 | 10 | 34 | 68 | 0 | 3,235 | 1,120 | 0.392857 | 0.346939 | 0.368515 | 0.344604 | 0.365520 | 0.375031 |

Opening means the first 10 moves or the whole game if shorter. The table covers 21,665 moves before sampling for training. A higher draw rate improves the zero reference automatically. Positions and playing policies change between blocks. A reduction in these errors alone cannot demonstrate learning.

## What would a second pass do?

A pass immediately after another pass ends the game. Counts below are decisions for the player to move. Each cell gives **opportunities / visited by search / played / forced**. The opportunities include unvisited legal passes. Every visited terminal pass returned the signed outcome for its mover. The distinct board count uses exact stone locations within each block and includes drawn games only.

| Block | Winning pass | Drawing pass | Losing pass | Distinct drawn boards |
|---:|---:|---:|---:|---:|
| 1 | 156 / 30 / 29 / 0 | 4 / 1 / 1 / 0 | 111 / 33 / 2 / 0 | 1 |
| 2 | 132 / 16 / 16 / 0 | 34 / 19 / 19 / 0 | 328 / 266 / 13 / 0 | 19 |
| 3 | 73 / 23 / 23 / 0 | 48 / 40 / 16 / 0 | 305 / 164 / 9 / 0 | 16 |
| 4 | 78 / 30 / 30 / 0 | 78 / 52 / 28 / 0 | 413 / 131 / 6 / 0 | 28 |
| 5 | 67 / 31 / 31 / 0 | 89 / 63 / 48 / 0 | 536 / 162 / 17 / 0 | 48 |
| 6 | 23 / 20 / 20 / 0 | 72 / 68 / 68 / 0 | 619 / 282 / 24 / 0 | 68 |

## Count each game once

At the first opportunity for either color to win by ending play, replace the actual choice with pass. The game ends there. Each column describes the real continuation for that player. Only the last two columns change who won. A delayed win is still a win.

| Block | No such choice | Took win | Won later | Drew instead | Lost instead |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 4 | 18 | 0 | 9 |
| 2 | 2 | 2 | 23 | 17 | 4 |
| 3 | 13 | 7 | 14 | 7 | 7 |
| 4 | 23 | 17 | 5 | 8 | 11 |
| 5 | 57 | 24 | 10 | 3 | 2 |
| 6 | 90 | 19 | 3 | 0 | 0 |

This exploratory rule applies to the saved prefix only. The result of alternative play after declining a drawn or losing pass is unknown. The [registered player](../../preregistration.md) does not have this intervention. [Explore each block](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#valueReplay).

## First missed winning pass in order

Game `dev-pilot-post-A-02/b01/g0000001`, move 99. X is Black, O is White. The top row is north. The model input ends with a move request.

```text
Go 9x9 komi 7 turn B last P0 passes 1
. X . . X X X O O
. . X X X X O . X
X X X O X X X . .
X X O . X O X X .
X X O X X . X X .
O X O X X X X X X
O X X O O X X X O
O O O O O X X X .
O O . O O X . X O
Move
```

The player chose **J2** with 16 visits. Pass had 0 visits and a network probability of 6.610% before exploration noise. Passing would have ended at Black minus White +18 after komi. The actual final margin was +69. A guaranteed win is one correct action. It need not be the only winning move.
