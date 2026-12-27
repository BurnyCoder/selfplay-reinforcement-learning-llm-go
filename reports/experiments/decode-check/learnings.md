# What the decoder check measures

Piecewise decoder replay on NVIDIA GeForce RTX 5070 Laptop GPU. 4,276,224 hidden feature comparisons including repeats. All matched, including cache states. The ratio of summed median step times was 3.89× with a concurrent self-play job. This excludes prompt prefill, capture, sampling, logging, training and search. It cannot predict end-to-end speed.

Device memory was shared with the long sampled answers of the active game. The difference between widths may reflect memory pressure. Future checks should run alone. This affects timing, not the recorded equality. Equality on this finite sample cannot rule out a discrepancy on new inputs or weights. A fresh implementation needs its own test.

[Design and references](../../reviews/35-decode-acceleration.md) · [All measurements](../../../results/checks/language-decode.json) · [Source](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/cb327e9d879eb1a3907408157eed726a46e8d302/src/go_study/decode_check.py)
