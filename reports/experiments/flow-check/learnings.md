# Decoder scheduling

Reusing exact-size graphs was rejected. 60/96 changing batches matched throughout. 0 hidden features and 432 cached tensors differed across checks. The ratio of rebuilding to reuse time was 34.35× in the median pass with one step per width. The test stresses capture cost and does not measure game speed.

We compared with ordinary Transformers and with the preceding exact-width implementation. Both reordering and admitting new rows were tested. These artificial batches change size at almost every decoder step. Real generation includes multiple steps at the same width, prefill, sampling, cache movement, logging, readouts and search. We do not extrapolate from this ratio. New batching can change floating-point rounding even if the implementation matches on the same batch. This check is independent of Go strength.

[Design and review](../../reviews/39-continuous-search.md) · [Complete comparison](../../../results/checks/language-decode-flow.json) · [Source](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/6216ba061ec239bd949f3b5f6f98bc8a8aa30c91/src/go_study/flow_check.py)
