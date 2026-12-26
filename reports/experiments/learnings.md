# Lessons and unresolved questions

## What prior work establishes

[AlphaZero](https://arxiv.org/pdf/1712.01815#page=3) gives a way to reinforce complete games through policy and value updates. [Gumbel AlphaZero](https://openreview.net/forum?id=bERaNdoegnO) targets policy improvement under limited search. [LoGos](../literature-review.md) motivates keeping expert data separate from pure self-play. None establishes that these checkpoints will improve at our budget. A fixed primary score and an independent-seed analysis constrain what we can claim.

## What the rehearsal found

An adjacent enemy chain extending beyond a move's immediate neighborhood could stop the native classical search from making progress. Inspecting the remaining frontier showed that toggling previously absent points added distant stones. Removing inspected points monotonically fixes the problem without a playout cutoff. The [regression](../../tests/test_opponents.py) and [scripted test record](../../results/rehearsal.json) document the repair. The [runtime review](../reviews/02-runtime.md) explains why scripted evidence cannot answer the research question.

## Run notes

<!-- begin runs -->
No model observations yet.
<!-- end runs -->
