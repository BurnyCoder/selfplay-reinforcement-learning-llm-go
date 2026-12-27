# Can the real training path fit its own labels?

**Review of the fixed-batch diagnostic · 27 December 2026.** The [prospective criteria](07-fixed-batch.md) were met. See the [complete inputs, outputs, baselines, gradients and compute](../experiments/fixed-batch/experiment.md) and [machine-readable trace](../../results/checks/fixed-batch.json). This positive result is limited to memorization on a deliberately repeated batch.

## Independent checks

I retrieved the pilot training files from the [public dataset](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/tree/c5f8e97d9ee0b47e4e021d1c04d64fc2d6710a73/runs/dev-pilot-post-A-02) without authentication. I joined the original optimizer prompts to the shuffled position IDs and, independently of the [sampler](../../src/go_study/fit_check.py), took the first distinct eligible prompt for each side and result sign. The identity, prompt, legal indices, search visit fractions and signed outcome agreed for every example. Both sides include a winning and losing target. Some boards came from the same game, so even the distinct prompts need not be statistically independent.

I recomputed each update's legal log normalizer with a maximum shift and [compensated summation](https://docs.python.org/3/library/math.html#math.fsum). I added the mean policy cross-entropy to the mean squared value error. The discrepancies agree with the reported floating-point tolerance. Computing the final excess cross-entropy separately per example and checking the largest absolute outcome error confirmed the decision. I compared the complete local transcript with the compressed journal. The [verification command](../../docs/audit.md#fixed-batch-diagnostic) also reconstructed the decision from the downloaded games and checked predictions following a fresh reload. The gradient norms are recorded observations. This audit cannot regenerate them solely from predictions.

## What this rules out

The common [update path](../../src/go_study/model.py) can change policy and value on this tiny sample. Even the example whose target favors a pass and whose mover lost was reproduced. The outcome is a label for the value head. The policy target still rewards matching the search visits, including in lost games. This is the [intended loss](../standardized-methods-review.md), so a near-perfect fit need not imply useful moves. The [losses against the original checkpoint](dev-pair-post-A-02.md) remain. Neither this diagnostic nor its weights enter subsequent play, model selection or the [study verdict](../preregistration.md).
