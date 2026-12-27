# Unbounded decoder timing

[Design and references](../../reviews/35-decode-acceleration.md) · [All measurements](../../../results/checks/language-decode-compact.json) · [Source](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/70889f1dfae865e4d6db72f59d483e30916ea7bb/src/go_study/decode_check.py)

Piecewise decoder replay on NVIDIA GeForce RTX 5070 Laptop GPU. 20,054,016 hidden feature comparisons including repeats. All matched, including cache states. The ratio of summed median step times was 4.04× without concurrent self-play. This excludes prompt prefill, capture, sampling, logging, training and search. It cannot predict end-to-end speed.

| Simultaneous rows | Ordinary ms per step | Replay ms per step |
|---:|---:|---:|
| 1 | 126.70 | 29.25 |
| 2 | 118.97 | 28.39 |
| 3 | 120.91 | 29.46 |
| 4 | 125.58 | 28.69 |
| 5 | 128.33 | 32.82 |
| 6 | 129.96 | 31.78 |
| 7 | 128.19 | 31.66 |
| 8 | 121.29 | 29.84 |
| 9 | 120.54 | 29.57 |
| 10 | 129.13 | 30.85 |
| 11 | 128.70 | 33.49 |
| 12 | 128.61 | 32.01 |
| 13 | 120.89 | 30.89 |
| 14 | 120.94 | 32.13 |
| 15 | 120.52 | 30.36 |
| 16 | 123.03 | 32.18 |

Full attention still runs in PyTorch on the growing sequence. We replay fixed-shape linear-attention layers between these attention operations. We compared the final hidden vectors at each step and the final dynamic keys, values, convolution and recurrent states. Both methods received the same saved inputs. No answer was generated or shortened by this timing check.

No other study process used the GPU. Each width is compared with its own ordinary execution. Changing batch membership can change floating-point results even when replay agrees within each shape. The probes do not cover every generated sequence or optimizer state.

Sampled peaks for decode-check-compact on the local GPU process interval include GPU % 61, VRAM MiB 4245.1, CPU % 64.2, system RAM GiB 18.084, process GiB 2.072, GPU W 46.702. Estimated whole-GPU energy 3.2944 Wh. Electricity cost unknown without a tariff. These readings include other GPU use and exclude CPU energy. No cloud job was billed.
