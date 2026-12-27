# Effects of batch shape

Padded decoder rejected. 8,852,974 of 20,193,280 hidden features differed, with 4,356 unequal cache tensors across checks. Exact-width decoder accepted. 0 of 20,193,280 hidden features differed, with 0 unequal cache tensors across checks. Step-time ratio 2.30×. Repeated teacher-forced steps only. Game time includes generation, search and other work.

Batch shape can change floating-point rounding. Keep the original weights, legal mask, sampling, complete responses and move-selection procedure intact. Benchmarks cannot cover every new position, answer length or future set of weights. Check the first step of each new graph at runtime and keep the ordinary reference if it disagrees.

[Protocol and references](../../reviews/38-graph-boundaries.md) · [Timing and equality checks](../../../results/checks/language-decode-partition.json) · [Source](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/a9c429086826f42f9601a7f05e884f950c9459d0/src/go_study/partition_check.py)
