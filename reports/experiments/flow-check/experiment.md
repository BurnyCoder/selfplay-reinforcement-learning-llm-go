# Interleaving independent Qwen requests

[Design and review](../../reviews/39-continuous-search.md) · [Complete comparison](../../../results/checks/language-decode-flow.json) · [Source](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/6216ba061ec239bd949f3b5f6f98bc8a8aa30c91/src/go_study/flow_check.py)

Reusing exact-size graphs was rejected. 60/96 changing batches matched throughout. 0 hidden features and 432 cached tensors differed across checks. The ratio of rebuilding to reuse time was 34.35× in the median pass with one step per width. The test stresses capture cost and does not measure game speed.

| Pass | Previous seconds | Reuse seconds |
|---:|---:|---:|
| 1 | 17.5610 | 9.0459 |
| 2 | 18.1130 | 0.5113 |
| 3 | 17.5395 | 0.5008 |

We compared with ordinary Transformers and with the preceding exact-width implementation. Both reordering and admitting new rows were tested. These artificial batches change size at almost every decoder step. Real generation includes multiple steps at the same width, prefill, sampling, cache movement, logging, readouts and search. We do not extrapolate from this ratio. New batching can change floating-point rounding even if the implementation matches on the same batch. This check is independent of Go strength.

Sampled peaks for flow-check on the local GPU process interval include GPU % 25, VRAM MiB 4945.3, CPU % 42.2, system RAM GiB 18.589, process GiB 2.317, GPU W 49.368. Estimated whole-GPU energy 0.6674 Wh. Electricity cost unknown without a tariff. These readings include other GPU use and exclude CPU energy. No cloud job was billed.
