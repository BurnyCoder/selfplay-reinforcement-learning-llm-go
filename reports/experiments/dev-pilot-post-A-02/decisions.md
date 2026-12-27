# How did Qwen choose a move?

These are two real self-play decisions by the same post-trained Qwen after its first block of Go training. Qwen outputs move scores and a position value. It generates no verbal explanation. We can trace the choice through the recorded probabilities, the exploration noise added during training, and the moves tried by search. Neither game belongs to the match against the starting player.

![Both positions and selected move statistics](../../../docs/assets/decisions.png)

[Evidence and move histories](../../../results/checks/decisions.json) · [Reproduce](../../../docs/audit.md#decisions) · [Selection and limits](../../reviews/22-decisions.md)

Network is the initial policy over legal moves. After noise is the root prior used during self-play. The mean return is the average result backed up from visited continuations for the current player. It can include model estimates. A terminal result comes from the referee. A dash means unvisited. Values run from −1 for loss to +1 for win, with 0 for draw. X is Black, O is White and P0 is a pass.

## Black at move 69

Black to move. The network favored F8. After exploration noise, pass ranked first. All 16 search visits went to pass. The opponent had just passed. Passing ended the game and won by 7 points.

Game `dev-pilot-post-A-02/b02/g0000018`. Initially 23 legal moves and value -0.036502. Table rows cover the initial favorite, the move played, and pass.

```text
Go 9x9 komi 7 turn B last P0 passes 1
. X X . . . X X X
X O O X X . X O X
. O O X X X X O .
O . X O O X O . .
. X X . O O X O O
X X X X O . X O O
X X X . O . X O .
O . X X . X . X .
O O O O . O . X X
Move
```

| Move | Network | After noise | Visits | Mean return |
|---|---:|---:|---:|---:|
| F8 | 9.10% | 8.45% | 0 | — |
| pass | 7.85% | 10.11% | 16 | +1.000 |

Recorded continuation from this decision — pass.

## White at move 54

White to move. The network favored C9. After exploration noise, B5 ranked first. All 16 search visits went to B5. Search never tried pass, even though it had 5.49% of the original probability. The mean return for B5 was +0.252. Passing would have won immediately by 4 points. Qwen played B5 and eventually lost by 8. The continuation shows a missed guaranteed win. It does not show that the played move forced a loss.

Game `dev-pilot-post-A-02/b02/g0000020`. Initially 32 legal moves and value -0.031898. Table rows cover the initial favorite, the move played, and pass.

```text
Go 9x9 komi 7 turn W last P0 passes 1
X X . X . . . X O
O O X . . O X . .
O . O X X O O . X
. . . X X O . . .
O . O . O O O X .
. X X . X X X O O
X O . . X . X O O
X . O . X . . O .
. X . X . X O . O
Move
```

| Move | Network | After noise | Visits | Mean return |
|---|---:|---:|---:|---:|
| C9 | 5.97% | 4.50% | 0 | — |
| B5 | 5.15% | 6.92% | 16 | +0.252 |
| pass | 5.49% | 4.12% | 0 | — |

Recorded continuation from this decision — B5 C9 F3 B6 J8 B7 D3 G2 J2 C6 B2 E8 D2 H1 pass G9 pass E9 pass J5 D4 H4 pass A1 C1 G6 H6 pass J2 G1 pass pass.
