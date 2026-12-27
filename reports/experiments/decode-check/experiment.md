# Unbounded decoder timing

[Design and references](../../reviews/35-decode-acceleration.md) · [All measurements](../../../results/checks/language-decode.json) · [Source](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/cb327e9d879eb1a3907408157eed726a46e8d302/src/go_study/decode_check.py)

Piecewise decoder replay on NVIDIA GeForce RTX 5070 Laptop GPU. 4,276,224 hidden feature comparisons including repeats. All matched, including cache states. The ratio of summed median step times was 3.89× with a concurrent self-play job. This excludes prompt prefill, capture, sampling, logging, training and search. It cannot predict end-to-end speed.

| Simultaneous rows | Ordinary ms per step | Replay ms per step |
|---:|---:|---:|
| 1 | 120.55 | 28.12 |
| 4 | 120.82 | 32.62 |
| 8 | 318.61 | 107.81 |
| 16 | 427.55 | 85.36 |

Full attention still runs in PyTorch on the growing sequence. We replay fixed-shape linear-attention layers between these attention operations. We compared the final hidden vectors at each step and the final dynamic keys, values, convolution and recurrent states. Both methods received the same saved inputs. No answer was generated or shortened by this timing check.

Device memory was shared with the long sampled answers of the active game. The difference between widths may reflect memory pressure. Future checks should run alone. This affects timing, not the recorded equality. Equality on this finite sample cannot rule out a discrepancy on new inputs or weights. A fresh implementation needs its own test.

Sampled peaks for decode-check on the local GPU process interval include GPU % 100, VRAM MiB 8126.9, CPU % 76.6, system RAM GiB 30.256, process GiB 5.179, GPU W 46.849. Estimated whole-GPU energy 1.8473 Wh. Electricity cost unknown without a tariff. These readings include other GPU use and exclude CPU energy. No cloud job was billed.
