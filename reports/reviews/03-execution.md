# Public checkpoint and GPU execution review

[Release receipt and anonymous player check](../../results/checks/public-timing.json) · [Calibration](../../results/runs/dev-timing9-post-A-01.json) · [Frozen decision](../../results/runtime.json) · [Relevant terminal events](../../results/checks/graph-replay.json)

## Could an external reader recover the artifacts?

I retrieved the released model file through [the public player](../../src/go_study/public_player.py) and the raw games through [Hub snapshot download](https://huggingface.co/docs/huggingface_hub/en/guides/download), both with authentication disabled. The original Qwen text weights were locally cached. The final adapter and head file matched its recorded digest. The public verification code reproduced the stored start-of-board prediction and two additional probes, checking every visit count and move exactly and checking logits and values within the declared tolerances. The signed-out copy of the training archive reproduced the [loss reconstruction](../../docs/audit.md) including the trace digest. This does not independently retrain a player or measure its strength.

The [deployed explorer](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/) replayed the saved timing game through the referee's final draw. In a fresh browser session the published site did not request local telemetry. Before relying on the local board, check the training status and timestamp. The last move can remain visible when the worker exits.

## Did the acceleration preserve prediction behavior?

No. In the [development check](../amendments.md) the logged ordinary forward, warmups and ordinary reference had identical prompts, logits and values on the first batch. The first graph replay failed [exact tensor equality](../../src/go_study/actor_graphs.py) against its reference. The check raised before returning the graph result to the journal. Consequently the discrepancy's magnitude and its effect on move selection are unknown. The false flags for later checks in [the record](../../results/runtime.json) mean equality was never established. Those checks did not run.

[PyTorch](https://docs.pytorch.org/docs/2.16/notes/numerical_accuracy.html) describes conditions in which mathematically equivalent computations can differ. The [capture documentation](https://docs.pytorch.org/docs/2.16/notes/cuda.html#sharing-memory-across-captures) also requires care with tensor lifetimes and independent, sequential replays. Neither establishes the cause here. The failure occurred on the first shape, before any sharing with a second graph. Do not relax the threshold or infer a speed difference. The [selection function](../../src/go_study/throughput.py) leaves graph replay disabled. All optimization steps and pilot predictions will use ordinary PyTorch execution.
