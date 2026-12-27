# Capturing stones and choosing a move

**27 December 2026 · exploratory, after the original pilot loss.** I saw completed [post-trained games](../experiments/head-to-head/experiment.md) and part of the Base batch as Black before choosing these illustrations. That batch already included wins and losses with very different final stone counts. Neither the games nor the illustrations can decide a training change on their own. The [majority rule](17-recovery-matches.md) stays fixed.

## Which decisions to show

Count turns **after the assigned opening** for each checkpoint separately, including forced moves and passes. Report search and direct play separately. A capture opportunity is a turn with at least one legal placement that removes opposing stones. Count whether the actual move took any, how many stones were taken, and the number of placements that removed the mover's own stones. Under [Tromp–Taylor rules 6–7](https://tromp.github.io/go.html) a capture is resolved before removal of a newly surrounded friendly group, and repetition is forbidden. Count the newly placed stone in a self-capture. Captured stones do not directly earn points under area scoring.

For each matched comparison examine every decision of **trained** Qwen under ordinary search. Keep the largest immediate capture played in a game it won. In a separate game it lost, keep the largest available capture at a turn when it took no stones. Prefer the earliest game in saved order and then the earliest turn on ties. If actions tie for the missed capture, take the first in board order from A1 across the row and then north. If an example is absent, say so. Report the full denominators alongside these deliberately extreme examples. This selection favors longer games. The players reach different boards. Even a high capture rate can be poor play.

The [rules](../../src/go_study/go.py) determine the immediate effect of a move. The [search record](../../src/go_study/search.py) gives policy probabilities before search, visits and average returns for visited moves. A move without visits has no observed return. Do not assign a zero estimate, invent a verbal explanation or infer that a different move would have changed the winner. The [opening comparison](23-openings.md) shows the two checkpoints acting on identical inputs. The later cases address a different question about choices within actual play.

## Why this check

[Chess-R1](https://arxiv.org/pdf/2507.00726v3#page=4) distinguishes puzzle accuracy from the quality of verbal output and checks elementary board understanding. Its [examples](https://arxiv.org/pdf/2507.00726v3#page=16) show that a successful move can be accompanied by an incorrect description of the position. We ground the comparison in an actual board transition and the model's recorded outputs. The [chess material probe](25-chess-history.md) motivated a check on reachable positions. Material gain in chess and capture in Go do not have equivalent strategic meaning.
