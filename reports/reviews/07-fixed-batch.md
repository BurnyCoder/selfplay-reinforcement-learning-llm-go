# Can the actual Qwen training path fit a fixed batch?

**Prospective engineering check, 27 December 2026, 00:14 UTC.** [The accepted plan](../plan.md#5-calibrate-on-separate-pilot-seeds) calls for a small fixed-batch test. The pilot has produced two collections of self-play games. Its second block of updates is in progress. I have seen aggregate training and search statistics, example moves and some prompts, including the [timing replay](05-search-diagnostics.md). I have not run this fit check or observed a match score. This is separate from the [preregistered claim](../preregistration.md).

## Design

After the first full post-trained pilot is trained, released, evaluated and released again, restore its **initial** adapter and heads onto the pinned post-trained decoder. Use a fresh optimizer. The targets come only from the pilot's first block of search-guided games, played before any parameter update. Use no test openings or expert data. Keep all diagnostic weights and logs separate. Never initialize another run from this exercise.

Take the first qualifying example in the recorded training permutation for each combination of player to move and non-draw outcome from that player's perspective. Require distinct prompts and at least two legal actions. Use one Black win, Black loss, White win and White loss, in encounter order. Abort and record the missing combination if any is absent. This deliberate balance prevents a prediction that depends only on color from fitting the outcomes. It is not representative sampling.

Use the [same update](../../src/go_study/model.py) with the pilot's optimizer, learning rates, clipping, policy and value losses and a single microbatch of the four positions. Repeat it without shuffling for 128 steps. This allows many attempts to memorize the same examples at low compute cost. No new search is run to change the labels. Compare a uniform legal policy with zero value, the original initialization, and the final diagnostic checkpoint. Use the fixed final step even if earlier losses are better. Preserve each pre-update prediction, the gradient norms, the final predictions and the learned weights. Verify the losses independently from the recorded logits, labels and masks.

[Karpathy](https://karpathy.github.io/2019/04/25/recipe/) and the [Lightning debugging guide](https://lightning.ai/docs/pytorch/stable/debug/debugging_intermediate.html#overfit-your-model-on-a-subset-of-data) propose fitting a very small sample as an implementation check. Unlike a single class ID, a visit distribution can have positive entropy. Its best possible cross-entropy can therefore be positive. Report the excess in natural-log units, [KL divergence](https://docs.pytorch.org/docs/2.16/generated/torch.nn.KLDivLoss.html), for each example.

$$
D_{\mathrm{KL}}(\pi\Vert p)=\sum_{a:\pi_a>0}\pi_a(\log \pi_a-\log p_a)=H(\pi,p)-H(\pi).
$$

## Decision and limits

Require finite nonzero first-step gradients on both head weight matrices. At the final step require each position to have KL at most 0.10 nats and absolute value error at most 0.25. For a one-move target, 0.10 allows probability down to $e^{-0.10}$ on that move. The value threshold requires a prediction at least 0.75 in the correct direction for these decisive outcomes. These are engineering choices for a stringent fit, not literature thresholds. A failure identifies limited fit under these settings and does not by itself identify a code fault. Success would show the model can memorize this batch. Neither result predicts generalization, evaluates an alternative training schedule or changes a study assignment.
