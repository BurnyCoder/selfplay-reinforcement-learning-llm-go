# Protocol amendments

The initial protocol incorporates the requested post-trained-first execution order before data collection. Preserve the [original registration](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/tree/preregistration-v1) and record changes chronologically.

## 26 December 2026, 21:35 UTC · Run search first

The requested execution order applies to the pilot and every study arm. At this point no project model has run. The first Qwen decision is a post-trained A search on 9×9. Play both sides with MCTS, finish games under the referee, update policy and value on those games, then generate fresh games with the updated actor. This is the [AlphaZero self-play reinforcement learning loop](https://arxiv.org/pdf/1712.01815#page=3). Each primary update fits the root visit fractions and the signed outcome for the player to move. The starting weights for the main pilot are independent of timing updates.

After publishing training, evaluate the initial and final weights with standard search enabled first. Only then evaluate direct play on the same pairings, including any scheduled first-block checks. Run post-trained A before Base A. This orders measurements without changing the registered direct-play hypothesis, study sample size, score thresholds, or analysis. No development trial counts toward the 180 jobs.
