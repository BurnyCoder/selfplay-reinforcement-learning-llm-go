# Study summary

**Primary experiment** · Qwen fills the role of AlphaZero’s network. After a complete English explanation, Qwen’s own vocabulary gives a legal policy and a value for the mover. MCTS selects one move. AdamW updates only LoRA from root visits and game outcomes. First use the probabilities of Qwen tokens, then test a second player that writes numeric scores and a value in tokens. Can it beat uniform random play before Go training? Can reinforcement learning make it beat its own starting checkpoint with equal search on both sides? Test both colors and repeat the first searched majority on new openings. [Language experiment](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/runs.md#one-reason-and-one-move) · [Head-to-head schedule](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/runs.md#head-to-head-priority)

**Primary language experiment · 2026-12-27 12:19:31 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 0/2 blocks saved, 0 optimizer updates · paused.** [Evidence](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-L-plain-02/experiment.md)

**Latest head-to-head** · Base, first block against its own start. Wins/draws/losses with search 11/0/21 (34.38% of points), without search 1/0/31 (3.12%). No searched majority for a trained player in the completed follow-ups.

**Post-trained pilot** · With search on both sides, trained Qwen lost all 32 games to its starting checkpoint. Without search the trained player scored 1.5/32 points (4.69%, wins / draws / losses = 1 / 1 / 30). The initial checkpoint scored higher in both modes. This comparison uses one development seed.

**Did it beat random play?** Against a bot that picks uniformly from legal moves, Qwen won 1/8 before Go training and 0/8 afterward with search. Without search it won 0/8 before and 1/8 afterward. In the separate head-to-head games with search, White passed on 18/271 turns before training and 245/316 afterward. Frequent passing is a clue. These games alone cannot establish why the trained player lost. [Random opponent](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-pilot-post-A-02/experiment.md) · [Pass counts](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/head-to-head/experiment.md#passes-after-the-opening)

**0/180 study runs evaluated** · 0/60 initial · 0/120 deferred · 0 study models trained · 180 evaluations outstanding · 3 development runs trained.

Latest record **dev-control-base-A-03**. It completed 32 games and 48 optimizer updates in 62.1 minutes of recorded block time. Scores against the fixed opponents are pending. This is development evidence only.

**Last operational snapshot** · 2026-12-27 12:19:31 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 0/2 blocks saved, 0 optimizer updates, 0 examples used by AdamW, minimum 256 per block · paused. At 15.2 min in this process, GPU 96%, VRAM 3067.5 MiB, CPU 15.9%, system RAM 17.682 GiB.

**Time estimate** · Conditional training projection is 5.57 h per model and 1,003.3 h for untrained assignments using the mean recorded time per complete training run. This excludes evaluations, teacher generation, uploads and interruptions. Other architectures can have different costs. Check each block and after interruptions. In dev-pilot-post-A-02, searched matches took 53.8 min and direct matches 3.2 min. Scaling from 8 to 16 games per batch for 582,656 outstanding study games gives 1,377 h of matches at fixed time per batch or 2,754 h at fixed time per game. Including training gives 99.2 or 156.6 continuous days, respectively. Neither scenario is a bound.

Post-trained Qwen starts with search-guided reinforcement learning. A rule engine supplies legal moves. Training fits the search visits and signed final outcomes. We evaluate with search first, then test direct play. Base starts independently. [Methods](standardized-methods-review.md) · [Order](amendments.md) · [Evidence](../results/study.json) · [Scripted check](../results/rehearsal.json)

| Run | Type | Board | Games | Updates | Minutes | Search | Direct |
|---|---|---:|---:|---:|---:|---|---|
| dev-timing9-post-A-01 | timing | 9×9 | 48 | 82 | 43.7 | Timing only | Timing only |
| dev-pilot-post-A-02 | development | 9×9 | 1,728 | 768 | 334.4 | 0.00% → 0.00% (+0.00 pp) | 0.00% → 0.00% (+0.00 pp) |
| dev-control-base-A-03 | development | 9×9 | 32 | 48 | 62.1 | Pending | Pending |

The [primary setup](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/language-protocol.md) trains post-trained Qwen with a reason before the two token distributions. It has no new Go output layers. Earlier timings omit language generation and cannot predict its cost.
### Follow-up results against the starting weights

Wins, draws and losses refer to the trained player. A draw earns half a point. Each new pair uses both colors on the same board. Only a repeat uses the reserved openings.

| Trained checkpoint | Updates | Searched W/D/L | Points | Direct W/D/L | Points |
|---|---:|---:|---:|---:|---:|
| [Base, first block](experiments/dev-match-base/experiment.md) | 48 | 11/0/21 | 11/32 | 1/0/31 | 1/32 |
[Primary language player](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-L-plain-02/experiment.md) · Primary language experiment · 2026-12-27 12:19:31 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 0/2 blocks saved, 0 optimizer updates · paused.
Black’s first turn before any Go update. Qwen ended its own explanation after 305 tokens. It favored G3 (30.22%) and estimated win / draw / loss at 96.88% / 2.79% / 0.33% (value +0.965). Self-play sampled G1 from the root visit counts. That move received 1 of 16 visits. A single opening does not measure playing strength. [Observation](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/results/checks/language-opening.json)
Greedy decoding without a cutoff. Qwen ended its empty-board explanation after 245 tokens. Before search it assigned pass 99.73% and estimated Black’s value at -0.269. On a later batch 3/15 replies were still running when we stopped the worker. One sequence of 14 tokens appeared 47 times in one unfinished reply. The search never selected a move. No game or optimizer update was completed. Qwen correctly calls the board empty, then invents a previous pass. The prompt says “Last move: none.” [Observation](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/results/checks/language-greedy.json)
Sampling until Qwen stopped. The empty-board response ended naturally after 268 tokens. Qwen gave pass 97.46% before search and estimated Black’s value at -0.518. In a later batch 11/15 replies ended and 4 were still in progress at the last snapshot. The longest unfinished prefix contained 6,046 tokens. The GPU ran out of memory before the first move. No training update followed. The board was empty. Qwen invented blocks for both colors and discussed checkmate, which is not a Go rule. White’s bonus is a score adjustment. [Evidence](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-L-sample-02/experiment.md)
Piecewise decoder replay on NVIDIA GeForce RTX 5070 Laptop GPU. 4,276,224 hidden feature comparisons including repeats. All matched, including cache states. The ratio of summed median step times was 3.89× with a concurrent self-play job. This excludes prompt prefill, capture, sampling, logging, training and search. It cannot predict end-to-end speed. [Measurement](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/decode-check/experiment.md)
Piecewise decoder replay on NVIDIA GeForce RTX 5070 Laptop GPU. 20,054,016 hidden feature comparisons including repeats. All matched, including cache states. The ratio of summed median step times was 4.04× without concurrent self-play. This excludes prompt prefill, capture, sampling, logging, training and search. It cannot predict end-to-end speed. [Measurement](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/decode-check-compact/experiment.md)
Before changing the schedule, 63 moves used 1,008 MCTS simulations and 680 new responses with 188,954 tokens excluding end markers. The longest response had 5,012 tokens. Counting each end marker as a draw, the average batch used 16.92% of 16 game slots. Identical requests can share a reply. This measures the workload, independently of GPU utilization. No optimizer step had occurred. [Schedule evidence](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/results/checks/language-schedule.json)
The first saved pause covered 32 moves in 16 parallel games and 512 simulations before any optimizer update. Across roots and leaves, 262 distinct prompts elicited 64,052 response tokens excluding end markers. The longest answer was 4,661 tokens. These games continue from the saved moves. [Pause evidence](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/results/checks/language-pause.json)
Reusing exact-size graphs was accepted. 96/96 changing batches matched throughout. 0 hidden features and 0 cached tensors differed across checks. The ratio of rebuilding to reuse time was 34.21× in the median pass with one step per width. The test stresses capture cost and does not measure game speed. [Report](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/flow-check-retest/experiment.md)
Padded decoder rejected. 8,852,974 of 20,193,280 hidden features differed, with 4,356 unequal cache tensors across checks. Exact-width decoder accepted. 0 of 20,193,280 hidden features differed, with 0 unequal cache tensors across checks. Step-time ratio 2.30×. Repeated teacher-forced steps only. Game time includes generation, search and other work. [Measurement](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/partition-check/experiment.md)
The stopped 12-token run reached the cutoff on 44/44 root explanations. 5/16 self-play games finished before the pause, with 0 optimizer updates. On the first empty board, Qwen gave pass 76.7% and A1 2.3%. Search visited them 4 and 2 times in 16 traversals. Self-play sampled A1. These games are excluded from later training. [Stopped run](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-L-02/experiment.md)
5/9 answers gave one legal move in the required format. 0/9 matched the move played. 2/9 reached the token limit. These selected examples measure neither playing strength nor the accuracy of the prose. [Language probe](experiments/dev-language-probe-post-A-02/experiment.md).
[How Qwen chose a move](experiments/dev-pilot-post-A-02/decisions.md) · A winning pass and a missed win with the same trained weights.
Taking the first winning second pass for Qwen would have changed 6 of 192 pilot matches and added 6 points across the scheduled games. This hypothetical total combines both checkpoints and modes. Official scores use the original moves. [Analysis protocol](reviews/10-development-values.md).
In the last block of dev-timing9-post-A-01, 160/160 opening decisions with alternatives put all 16 visits on the first move explored. The second traversal repeated that move 160/160 times with the recorded value term and 19/160 times with that term set to zero. Removing it prevented 141 repeats and introduced 0. This exploratory replay measures search behavior. It cannot establish a change in playing strength. [Positions and paired counts](experiments/dev-timing9-post-A-01/search.md).
In the last block of dev-pilot-post-A-02, 1,065/1,440 opening decisions with alternatives put all 16 visits on the first move explored. The second traversal repeated that move 1,439/1,440 times with the recorded value term and 1,435/1,440 times with that term set to zero. Removing it prevented 4 repeats and introduced 0. This exploratory replay measures search behavior. It cannot establish a change in playing strength. [Positions and paired counts](experiments/dev-pilot-post-A-02/search.md).
Among the pilot's training positions with a legal placement, White passed on 104/1,518 turns in the first block and 920/1,476 in the last. Even in White victories in the last block, 145/247 selected White turns were passes. Search assigned pass 59.0% of visits on those turns. A win label alone would retain many passes. [Training targets](experiments/dev-pilot-post-A-02/training-passes.md).
Search predicted self-play outcomes with lower mean squared error than the network alone in 16 of 16 blocks over full games and 10 of 16 in the opening. A second pass would have won immediately in 1,160 positions. Search visited pass in 652 and the player chose it in 638. Taking the first winning second pass for either side would have changed 69 of 1,728 results. The player with that opportunity later drew 36 games and lost 33. This replay measures decisions in the recorded games. Playing strength requires separate matches. [Outcome and pass analysis](experiments/dev-pilot-post-A-02/values.md).
Across all reported blocks, 675 of 765 drawn games ended without a stone removed or a point of empty territory awarded. The separate prediction for blocks 8–16 is **supported** (519 qualifying draws among 527 observed in that window). [What determined the tied scores](reviews/14-drawn-games.md).
In the first 4 pilot blocks, 16,746 of 50,956 repeat predictions differed from the first reading of the same prompt under fixed weights. In 119 cases the two readings shared no highest-scoring legal move. Comparing each prompt with its first reading at the same batch size gave 0 differences in 31,458 repeats. These are network scores inside search. The actual player samples from visit counts. [Batch size and legal moves](reviews/13-batch-timing.md).
A checkpoint write failed in block 2 of dev-pilot-post-A-02. We repeated 48 updates on the same positions in the same order. The highest-scoring legal move differed on 96 of 3,072 positions (3.125%). Only the resumed updates feed the next player. This measures sensitivity during training. [Restart analysis and time cost](reviews/08-recovery.md).
The initial post-trained player met the fixed-batch criteria after 128 updates on 4 positions. The largest policy KL was 5.801e-05 nats and the largest absolute outcome error was 0.0003008. These positions were used for training. The test measures memorization. [Fixed-batch diagnostic](experiments/fixed-batch/experiment.md).
[Checkpoint matches by opening, color and mode](experiments/head-to-head/experiment.md) · [Interpretation](experiments/head-to-head/learnings.md).

## Matched model comparisons in the earlier protocol

Mean changes are percentage points on the fixed tactical and classical MCTS panel. Each row aggregates only evaluated study seeds. [Protocol](preregistration.md) · [Matched effects and thresholds](comparisons.md) · [Raw records](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay)

| Starting weights | Arm | Intervention | Trained | Evaluated | Search Δ | Direct Δ |
|---|---|---|---:|---:|---:|---:|
| Post | A | Self-play | 0/18 | 0/18 | Pending | Pending |
| Base | A | Self-play | 0/18 | 0/18 | Pending | Pending |
| Post | B | Token moves | 0/8 | 0/8 | Pending | Pending |
| Base | B | Token moves | 0/8 | 0/8 | Pending | Pending |
| Post | H | Heads only | 0/8 | 0/8 | Pending | Pending |
| Base | H | Heads only | 0/8 | 0/8 | Pending | Pending |
| Random | A | Self-play | 0/8 | 0/8 | Pending | Pending |
| Post | G | Gumbel | 0/8 | 0/8 | Pending | Pending |
| Base | G | Gumbel | 0/8 | 0/8 | Pending | Pending |
| Post | X | Full training | 0/8 | 0/8 | Pending | Pending |
| Base | X | Full training | 0/8 | 0/8 | Pending | Pending |
| Random | X | Full training | 0/8 | 0/8 | Pending | Pending |
| Post | C | Relabel A | 0/8 | 0/8 | Pending | Pending |
| Base | C | Relabel A | 0/8 | 0/8 | Pending | Pending |
| Post | D | Relabel B | 0/8 | 0/8 | Pending | Pending |
| Base | D | Relabel B | 0/8 | 0/8 | Pending | Pending |
| Post | E | Imitate, head | 0/8 | 0/8 | Pending | Pending |
| Base | E | Imitate, head | 0/8 | 0/8 | Pending | Pending |
| Post | F | Imitate, tokens | 0/8 | 0/8 | Pending | Pending |
| Base | F | Imitate, tokens | 0/8 | 0/8 | Pending | Pending |
