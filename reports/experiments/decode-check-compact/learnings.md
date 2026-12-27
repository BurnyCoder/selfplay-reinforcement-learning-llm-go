# What the decoder check measures

Piecewise decoder replay on NVIDIA GeForce RTX 5070 Laptop GPU. 20,054,016 hidden feature comparisons including repeats. All matched, including cache states. The ratio of summed median step times was 4.04× without concurrent self-play. This excludes prompt prefill, capture, sampling, logging, training and search. It cannot predict end-to-end speed.

No other study process used the GPU. Each width is compared with its own ordinary execution. Changing batch membership can change floating-point results even when replay agrees within each shape. The probes do not cover every generated sequence or optimizer state.

[Design and references](../../reviews/35-decode-acceleration.md) · [All measurements](../../../results/checks/language-decode-compact.json) · [Source](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/70889f1dfae865e4d6db72f59d483e30916ea7bb/src/go_study/decode_check.py)
