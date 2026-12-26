# Independent check of the first Qwen training record

[Development record](../../results/runs/dev-timing9-post-A-01.json) · [Block and update tables](../experiments/dev-timing9-post-A-01/experiment.md) · [Tests](../../results/checks/timing-tests.json) · [Protocol](../preregistration.md#pilot-and-final-lock)

## Is this reinforcement learning?

Yes, in the sense of [AlphaZero self-play](https://arxiv.org/pdf/1712.01815#page=3). Each new block uses the player updated on its previous games. [The runner](../../src/go_study/training.py) finishes games with the policy fixed during collection, shuffles eligible positions and trains once on the selected examples. [The rollouts](../../src/go_study/rollout.py) give the player to move a signed outcome. Search supplies the target distribution, so the policy receives an indirect learning signal from game results via the value function. There is no separate policy-gradient estimator. The timing job used the pure source throughout.

I checked the possibility of a decreasing logged loss with unchanged weights, wrong player signs or a stale actor. [Reconstruction](../../src/go_study/audit.py) replays histories, verifies terminal outcomes and derives perspective by ply parity. It normalizes the integer visit counts, applies the legal mask and reconstructs policy and value losses from saved outputs with double-precision arithmetic. See the [maximum discrepancies and weight comparisons](../experiments/dev-timing9-post-A-01/experiment.md#verifying-the-reinforcement-learning-update). Both heads and every effective adapter matrix changed by the first saved checkpoint and also differ from initialization at the end. Fresh-load checks cover a limited set of positions. They cannot establish equivalence everywhere or independently reproduce the whole training trajectory.

## Could a worse player yield better diagnostics?

Yes. The [training curves](../../docs/assets/training.png) show lower loss on the last minibatch and narrower root support over the blocks. The data change with the player. A search can concentrate on an unhelpful move. Predicting draws can also lower the squared value error on a distribution with more draws. The [block table](../experiments/dev-timing9-post-A-01/experiment.md#training-blocks) shows more draws late, with no games that consisted solely of the opening passes. Long games still admit poor play. The average signed reward is close to zero in part because both sides of each game contribute alternating examples.

I would reject any claim of improved strength here. The next check is the [separate pilot](../amendments.md) with search on first, followed by direct play on identical pairs. Track pass behavior, draws, the breadth of the search and opponent-specific results. Retain unfavorable outcomes. These checks cannot change the registered endpoint.

## Timing decision and limits

The [calibration rule](../../src/go_study/calibration.py) used only elapsed seconds and selected positions. The slowest group time determines the board, whereas the lowest rate determines the training volume. They came from different groups. Timing weights are discarded as an initialization. [Elapsed time and resource samples](../progress.md) include a process interval longer than the sum of the measured blocks. Whole-device samples cannot isolate the process's energy use. Scenarios in the progress report depend on game lengths, surplus games and update cost. No conclusion about feasibility of the entire matrix in a week follows from this sample.

**Disposition.** Accept the timing choice and release the checkpoint as development evidence only. Keep the scheduled execution check separate from the training measurement. A matched comparison of learned play remains outstanding.
