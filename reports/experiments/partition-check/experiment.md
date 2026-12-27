# Decoder projections during natural-length generation

[Protocol and references](../../reviews/38-graph-boundaries.md) · [Timing and equality checks](../../../results/checks/language-decode-partition.json) · [Source](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/a9c429086826f42f9601a7f05e884f950c9459d0/src/go_study/partition_check.py)

Padded decoder rejected. 8,852,974 of 20,193,280 hidden features differed, with 4,356 unequal cache tensors across checks. Exact-width decoder accepted. 0 of 20,193,280 hidden features differed, with 0 unequal cache tensors across checks. Step-time ratio 2.30×. Repeated teacher-forced steps only. Game time includes generation, search and other work.

We compared the same saved prompt continuations with the prior piecewise decoder. Each time is the median of three paired totals over two prompt sets, divided by steps. The ratio sums medians before dividing. Separate checks against ordinary Transformers removed one row and reversed the others at every step. Exact means the hidden states and all checked cache tensors were identical. Counts include repeats and these extra checks. Timings omit graph creation, prompt processing, sampling, logs, optimization and Go search.

## Padded projections

Maximum absolute hidden difference 0.5.

| Rows | Prior ms | Candidate ms | Exact in timing check | Exact after reordering |
|---:|---:|---:|:---:|:---:|
| 1 | 27.224 | 16.082 | False | False |
| 2 | 28.682 | 15.802 | False | False |
| 3 | 26.419 | 16.831 | False | False |
| 4 | 22.713 | 16.397 | False | False |
| 5 | 22.453 | 16.783 | False | False |
| 6 | 23.370 | 16.479 | False | False |
| 7 | 24.211 | 17.382 | False | False |
| 8 | 23.765 | 16.765 | False | False |
| 9 | 23.561 | 16.762 | False | False |
| 10 | 28.420 | 17.928 | False | False |
| 11 | 28.929 | 17.956 | False | False |
| 12 | 28.192 | 17.535 | False | False |
| 13 | 27.136 | 18.113 | False | False |
| 14 | 29.377 | 17.846 | False | False |
| 15 | 28.257 | 17.468 | False | False |
| 16 | 27.231 | 17.706 | True | True |

## Projections at the actual width

Maximum absolute hidden difference 0.

| Rows | Prior ms | Candidate ms | Exact in timing check | Exact after reordering |
|---:|---:|---:|:---:|:---:|
| 1 | 27.996 | 7.365 | True | True |
| 2 | 27.001 | 8.000 | True | True |
| 3 | 27.263 | 8.920 | True | True |
| 4 | 25.828 | 9.404 | True | True |
| 5 | 29.884 | 9.604 | True | True |
| 6 | 30.427 | 9.983 | True | True |
| 7 | 26.426 | 10.848 | True | True |
| 8 | 26.122 | 11.262 | True | True |
| 9 | 30.316 | 11.790 | True | True |
| 10 | 26.476 | 12.122 | True | True |
| 11 | 26.276 | 12.703 | True | True |
| 12 | 26.044 | 13.925 | True | True |
| 13 | 30.239 | 15.409 | True | True |
| 14 | 25.615 | 15.877 | True | True |
| 15 | 25.643 | 16.320 | True | True |
| 16 | 27.276 | 17.623 | True | True |

Batch shape can change floating-point rounding. Keep the original weights, legal mask, sampling, complete responses and move-selection procedure intact. Benchmarks cannot cover every new position, answer length or future set of weights. Check the first step of each new graph at runtime and keep the ordinary reference if it disagrees.

Sampled peaks for partition-check on the local GPU process interval include GPU % 95, VRAM MiB 5137.0, CPU % 46.6, system RAM GiB 18.457, process GiB 2.094, GPU W 59.439. Estimated whole-GPU energy 3.4799 Wh. Electricity cost unknown without a tariff. These readings include other GPU use and exclude CPU energy. No cloud job was billed.
