# Interleaving independent Qwen requests

[Design and review](../../reviews/39-continuous-search.md) · [Complete comparison](../../../results/checks/language-decode-flow-retest.json) · [Source](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/2a775aacdf840a2bb8cb0f72f13f4869829b7f2c/src/go_study/flow_check.py)

Reusing exact-size graphs was accepted. 96/96 changing batches matched throughout. 0 hidden features and 0 cached tensors differed across checks. The ratio of rebuilding to reuse time was 34.21× in the median pass with one step per width. The test stresses capture cost and does not measure game speed.

| Pass | Previous seconds | Reuse seconds |
|---:|---:|---:|
| 1 | 16.6571 | 8.6007 |
| 2 | 16.9471 | 0.4840 |
| 3 | 17.4874 | 0.4954 |

We compared with ordinary Transformers and with the preceding exact-width implementation. Both reordering and admitting new rows were tested. These artificial batches change size at almost every decoder step. Real generation includes multiple steps at the same width, prefill, sampling, cache movement, logging, readouts and search. We do not extrapolate from this ratio. New batching can change floating-point rounding even if the implementation matches on the same batch. This check is independent of Go strength.

Sampled peaks for flow-check-retest on the local GPU process interval include GPU % 29, VRAM MiB 4946.7, CPU % 32.5, system RAM GiB 18.38, process GiB 2.317, GPU W 49.117. Estimated whole-GPU energy 0.6339 Wh. Electricity cost unknown without a tariff. These readings include other GPU use and exclude CPU energy. No cloud job was billed.
