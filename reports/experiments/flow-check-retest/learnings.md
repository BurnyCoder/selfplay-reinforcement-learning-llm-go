# Decoder scheduling

Reusing exact-size graphs was accepted. 96/96 changing batches matched throughout. 0 hidden features and 0 cached tensors differed across checks. The ratio of rebuilding to reuse time was 34.21× in the median pass with one step per width. The test stresses capture cost and does not measure game speed.

We compared with ordinary Transformers and with the preceding exact-width implementation. Both reordering and admitting new rows were tested. These artificial batches change size at almost every decoder step. Real generation includes multiple steps at the same width, prefill, sampling, cache movement, logging, readouts and search. We do not extrapolate from this ratio. New batching can change floating-point rounding even if the implementation matches on the same batch. This check is independent of Go strength.

[Design and review](../../reviews/39-continuous-search.md) · [Complete comparison](../../../results/checks/language-decode-flow-retest.json) · [Source](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/2a775aacdf840a2bb8cb0f72f13f4869829b7f2c/src/go_study/flow_check.py)
