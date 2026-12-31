# Could the player anticipate a win?

The search estimate includes the root prediction once. Averaging squared error within games, then across games, it fit self-play outcomes better than the network alone in 16 of 16 blocks over full games and 10 of 16 in the opening. A second pass would have won immediately in 1,160 positions. Search visited pass in 652 and the player chose it in 638. Taking the first winning second pass for either side would have changed 69 of 1,728 results. The player with that opportunity later drew 36 games and lost 33. This replay measures decisions in the recorded games. Playing strength requires separate matches.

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
| 7 | 128 | 67 | 3 | 58 | 0 | 3,334 | 1,280 | 0.546875 | 0.296875 | 0.828378 | 0.656348 | 0.872752 | 0.838470 |
| 8 | 128 | 65 | 21 | 42 | 0 | 3,265 | 1,280 | 0.671875 | 0.553711 | 0.581913 | 0.480078 | 0.569750 | 0.578474 |
| 9 | 128 | 51 | 36 | 41 | 0 | 3,081 | 1,279 | 0.679688 | 0.665955 | 0.721425 | 0.601096 | 0.696076 | 0.738925 |
| 10 | 128 | 63 | 21 | 44 | 0 | 3,148 | 1,280 | 0.656250 | 0.548584 | 0.520404 | 0.399640 | 0.610476 | 0.527500 |
| 11 | 128 | 50 | 26 | 52 | 0 | 3,098 | 1,280 | 0.593750 | 0.558594 | 0.510268 | 0.393038 | 0.528592 | 0.537410 |
| 12 | 128 | 45 | 13 | 70 | 0 | 3,089 | 1,280 | 0.453125 | 0.390625 | 0.428545 | 0.319923 | 0.414783 | 0.408634 |
| 13 | 128 | 46 | 12 | 70 | 0 | 3,156 | 1,280 | 0.453125 | 0.382568 | 0.344716 | 0.284649 | 0.382525 | 0.376807 |
| 14 | 144 | 34 | 34 | 76 | 0 | 3,408 | 1,440 | 0.472222 | 0.472222 | 0.437087 | 0.368008 | 0.478459 | 0.460420 |
| 15 | 144 | 37 | 53 | 54 | 0 | 3,406 | 1,440 | 0.625000 | 0.612654 | 0.468174 | 0.394166 | 0.602662 | 0.572252 |
| 16 | 144 | 39 | 27 | 78 | 0 | 3,405 | 1,440 | 0.458333 | 0.451389 | 0.438233 | 0.379436 | 0.533752 | 0.613955 |

Opening means the first 10 moves or the whole game if shorter. The table covers 54,055 moves before sampling for training. A higher draw rate improves the zero reference automatically. Positions and playing policies change between blocks. A reduction in these errors alone cannot demonstrate learning.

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
| 7 | 138 / 71 / 64 / 0 | 130 / 60 / 58 / 0 | 775 / 34 / 6 / 0 | 57 |
| 8 | 77 / 66 / 65 / 0 | 113 / 78 / 42 / 0 | 753 / 125 / 21 / 0 | 41 |
| 9 | 54 / 52 / 50 / 0 | 91 / 74 / 41 / 0 | 755 / 149 / 37 / 0 | 40 |
| 10 | 72 / 64 / 63 / 0 | 107 / 78 / 44 / 0 | 763 / 109 / 21 / 0 | 43 |
| 11 | 55 / 52 / 50 / 0 | 100 / 82 / 52 / 0 | 756 / 135 / 26 / 0 | 49 |
| 12 | 58 / 45 / 45 / 0 | 115 / 76 / 70 / 0 | 760 / 51 / 13 / 0 | 62 |
| 13 | 51 / 44 / 44 / 0 | 115 / 77 / 70 / 0 | 766 / 61 / 14 / 0 | 65 |
| 14 | 36 / 33 / 33 / 0 | 110 / 84 / 76 / 0 | 857 / 66 / 35 / 0 | 69 |
| 15 | 43 / 37 / 37 / 0 | 90 / 63 / 54 / 0 | 852 / 75 / 53 / 0 | 51 |
| 16 | 47 / 38 / 38 / 0 | 112 / 79 / 78 / 0 | 859 / 76 / 28 / 0 | 63 |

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
| 7 | 58 | 24 | 45 | 1 | 0 |
| 8 | 63 | 54 | 11 | 0 | 0 |
| 9 | 77 | 48 | 3 | 0 | 0 |
| 10 | 65 | 55 | 8 | 0 | 0 |
| 11 | 78 | 45 | 5 | 0 | 0 |
| 12 | 83 | 34 | 11 | 0 | 0 |
| 13 | 82 | 41 | 5 | 0 | 0 |
| 14 | 111 | 31 | 2 | 0 | 0 |
| 15 | 107 | 31 | 6 | 0 | 0 |
| 16 | 105 | 32 | 7 | 0 | 0 |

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
