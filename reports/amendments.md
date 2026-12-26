# Protocol amendments

The initial protocol incorporates the requested post-trained-first execution order before data collection. Preserve the [original registration](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/tree/preregistration-v1) and record changes chronologically.

## 26 December 2026, 21:35 UTC · Run search first

The requested execution order applies to the pilot and every study arm. At this point no project model has run. The first Qwen decision is a post-trained A search on 9×9. Play both sides with MCTS, finish games under the referee, update policy and value on those games, then generate fresh games with the updated actor. This is the [AlphaZero self-play reinforcement learning loop](https://arxiv.org/pdf/1712.01815#page=3). Each primary update fits the root visit fractions and the signed outcome for the player to move. The starting weights for the main pilot are independent of timing updates.

After publishing training, evaluate the initial and final weights with standard search enabled first. Only then evaluate direct play on the same pairings, including any scheduled first-block checks. Run post-trained A before Base A. This orders measurements without changing the registered direct-play hypothesis, study sample size, score thresholds, or analysis. No development trial counts toward the 180 jobs.

## 26 December 2026, 22:40 UTC · Engineering check after calibration

The first timing group has completed and the second is underway. The board and cost rule still uses only elapsed time and counts, with all calibration work using the original PyTorch execution path. No match score, training loss, game outcome or result of the engineering check informed its design.

After publishing the timing player for the selected board, [check CUDA graph replay](../src/go_study/throughput.py) on this same player. [PyTorch](https://docs.pytorch.org/docs/2.16/notes/cuda.html#cuda-graphs) can replay a fixed sequence of GPU operations and avoid some CPU launch overhead. Use a single worker, exact shapes and a [shared graph pool](https://github.com/pytorch/pytorch/blob/main/docs/source/notes/cuda.md#sharing-memory-across-captures) for independent nonconcurrent calls. Verify equality for every batch size from one to sixteen on deterministic development positions at the start and after switching to the final checkpoint. On the final weights require the same PUCT moves, probabilities, values, edge returns, visit vectors, targets and counts in a separate full search.

For the engineering decision compare the sum of median synchronized times for three calls at each batch size 16, 8, 4 and 1, alternating which path runs first. Include input preparation, host transfers and logs. A speed ratio of at least 1.10 with an increase of at most 1,024 MiB in reserved GPU memory and exact comparisons enables replay for the post-trained A development pilot only. The thresholds are operational choices to require a visible benefit while preserving headroom for backpropagation. The measurement excludes initial capture. It cannot predict the total speedup of an entire run. An unsupported graph leaves the original implementation in place.

Training uses ordinary gradient computation throughout. Inference rechecks the first use of each captured shape after every weight change. Warmup and verification forwards use the same positions and are logged separately. They do not add root traversals. Preserve all timing records, the fixed volume and the order of experiments. No registered comparison uses this extension without a separate pre-study decision in the lock.
