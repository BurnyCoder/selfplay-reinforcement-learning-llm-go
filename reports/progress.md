# Progress

## Latest verified status

<!-- begin status -->
**Primary experiment** · Qwen fills the role of AlphaZero’s network. After a complete English explanation, Qwen’s own vocabulary gives a legal policy and a value for the mover. MCTS selects one move. AdamW updates only LoRA from root visits and game outcomes. First use the probabilities of Qwen tokens, then test written scores and a value in tokens. If the probability player fails either majority, first try [learning from proven pass outcomes](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/terminal-protocol.md). Can it beat uniform random play before Go training? Can reinforcement learning make it beat its own starting checkpoint with equal search on both sides? Test both colors and repeat the first searched majority on new openings. [Language experiment](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/runs.md#one-reason-and-one-move) · [Head-to-head schedule](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/runs.md#head-to-head-priority) · [Verify a released player](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/docs/audit.md#primary-language-player)

**Primary language experiment · 2026-12-27 21:20:50 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates, 6/16 games entering move 54 in the current batch · in progress. At the 21:20:01 UTC save for this block, 10/16 games had ended, with 528 moves and 8,448 simulations across all started games. After Windows restarted, the second block resumed with all 4 updates and 492 saved moves intact. Of 12 decisions replayed after that save, 11 had identical histories. The generated text changed on 0 of those positions, visits changed on 3 and the played move changed on 1. Only the resumed games supply targets. Across 5 recorded training intervals through 2026-12-27 21:20:50 UTC, the meter covered 5.27 hours. Estimated whole-GPU energy was 293.46 Wh and sampled peak VRAM was 8,063 MiB. These readings include other GPU use and exclude CPU power and gaps between processes.** [Evidence](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-L-plain-02/experiment.md)

**Numeric experiment · training and matched results pending.** [Written scores](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-N-digits-02/experiment.md)

| Training condition | Updates | Vs start, search | Vs start, direct | Start vs bot | Trained vs bot |
|---|---:|---:|---:|---:|---:|
| [English, token probabilities](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-L-plain-02/experiment.md) | 4 so far | Pending | — | Pending | Pending |
| [English, written scores](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-N-digits-02/experiment.md) | Pending | Pending | — | Pending | Pending |
| [Post-trained, Go heads](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/head-to-head/experiment.md) | 768 | 0/0/32 | 1/1/30 | 1/0/7 | 0/0/8 |
| [Base, first block](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-match-base/experiment.md) | 48 | 11/0/21 | 1/0/31 | — | — |

Each cell shows wins / draws / losses for the named player. “Start” means the same model before Go reinforcement learning. Each checkpoint pair swaps colors with equal search budgets. Direct play disables search on both sides. The bot chooses uniformly among legal moves including pass. Only Qwen searches in the bot columns. Training volumes and openings differ between rows. A dash means no separate score in this row.

**Latest head-to-head** · Base, first block against its own start. Wins/draws/losses with search 11/0/21 (34.38% of points), without search 1/0/31 (3.12%). No searched majority for a trained player in the completed follow-ups.

**Post-trained pilot** · With search on both sides, trained Qwen lost all 32 games to its starting checkpoint. Without search the trained player scored 1.5/32 points (4.69%, wins / draws / losses = 1 / 1 / 30). The initial checkpoint scored higher in both modes. This comparison uses one development seed.

**Did it beat random play?** Against a bot that picks uniformly from legal moves, Qwen won 1/8 before Go training and 0/8 afterward with search. Without search it won 0/8 before and 1/8 afterward. In the separate head-to-head games with search, White passed on 18/271 turns before training and 245/316 afterward. Frequent passing is a clue. These games alone cannot establish why the trained player lost. [Random opponent](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-pilot-post-A-02/experiment.md) · [Pass counts](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/head-to-head/experiment.md#passes-after-the-opening)

**0/180 study runs evaluated** · 0/60 initial · 0/120 deferred · 0 study models trained · 180 evaluations outstanding · 3 development runs trained.

Latest record **dev-control-base-A-03**. It completed 32 games and 48 optimizer updates in 62.1 minutes of recorded block time. Scores against the fixed opponents are pending. This is development evidence only.

**Last operational snapshot** · 2026-12-27 21:20:50 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates, 256 examples used by AdamW, minimum 256 per block, 6/16 games entering move 54 in the current batch · in progress. At 10.7 min in this process, GPU 68%, VRAM 4647.8 MiB, CPU 47.7%, system RAM 19.923 GiB. At the 21:20:01 UTC save for this block, 10/16 games had ended, with 528 moves and 8,448 simulations across all started games. Completed games supplied 204 signed training targets. Each batch must finish before updates, even after reaching the position minimum.

**Time estimate** · Conditional training projection is 5.57 h per model and 1,003.3 h for untrained assignments using the mean recorded time per complete training run. This excludes evaluations, teacher generation, uploads and interruptions. Other architectures can have different costs. Check each block and after interruptions. In dev-pilot-post-A-02, searched matches took 53.8 min and direct matches 3.2 min. Scaling from 8 to 16 games per batch for 582,656 outstanding study games gives 1,377 h of matches at fixed time per batch or 2,754 h at fixed time per game. Including training gives 99.2 or 156.6 continuous days, respectively. Neither scenario is a bound.

Sampled peaks for dev-control-base-A-03 on the local GPU process interval include GPU % 97, VRAM MiB 4085.1, CPU % 70.4, system RAM GiB 21.195, process GiB 2.591, GPU W 60.737. Estimated whole-GPU energy 43.8453 Wh. Electricity cost unknown without a tariff. These readings include other GPU use and exclude CPU energy. No cloud job was billed.

The [primary setup](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/language-protocol.md) trains post-trained Qwen with a reason before the two token distributions. It has no new Go output layers. Earlier timings omit language generation and cannot predict its cost.

### Follow-up results against the starting weights

Wins, draws and losses refer to the trained player. A draw earns half a point. Each new pair uses both colors on the same board. Only a repeat uses the reserved openings.

| Trained checkpoint | Updates | Searched W/D/L | Points | Direct W/D/L | Points |
|---|---:|---:|---:|---:|---:|
| [Base, first block](experiments/dev-match-base/experiment.md) | 48 | 11/0/21 | 11/32 | 1/0/31 | 1/32 |

[Primary language player](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-L-plain-02/experiment.md) · Primary language experiment · 2026-12-27 21:20:50 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates, 6/16 games entering move 54 in the current batch · in progress. At the 21:20:01 UTC save for this block, 10/16 games had ended, with 528 moves and 8,448 simulations across all started games. After Windows restarted, the second block resumed with all 4 updates and 492 saved moves intact. Of 12 decisions replayed after that save, 11 had identical histories. The generated text changed on 0 of those positions, visits changed on 3 and the played move changed on 1. Only the resumed games supply targets. Across 5 recorded training intervals through 2026-12-27 21:20:50 UTC, the meter covered 5.27 hours. Estimated whole-GPU energy was 293.46 Wh and sampled peak VRAM was 8,063 MiB. These readings include other GPU use and exclude CPU power and gaps between processes.

[Written move scores and value](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-N-digits-02/experiment.md) · Numeric experiment · training and matched results pending.

Block one used the starting player. It played 16 games and searched 284 turns with 4,544 simulations. For 3,450 distinct root and leaf prompts Qwen generated 1,161,911 tokens, median 188, longest 7,902, excluding end markers. Qwen favored the mover on 280/284 turns. Mean squared error on the final result was 1.619 for the network, 1.024 for the average search return and 1.000 for a constant zero prediction. Then 4 AdamW steps on 256 replay draws (171 distinct turns) changed 30/30 LoRA modules. This verifies an update. Strength needs separate games. [Evidence](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-L-plain-02/experiment.md#first-block)

Black’s first turn before any Go update. Qwen ended its own explanation after 305 tokens. It favored G3 (30.22%) and estimated win / draw / loss at 96.88% / 2.79% / 0.33% (value +0.965). Self-play sampled G1 from the root visit counts. That move received 1 of 16 visits. A single opening does not measure playing strength. [Observation](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/results/checks/language-opening.json)

Greedy decoding without a cutoff. Qwen ended its empty-board explanation after 245 tokens. Before search it assigned pass 99.73% and estimated Black’s value at -0.269. On a later batch 3/15 replies were still running when we stopped the worker. One sequence of 14 tokens appeared 47 times in one unfinished reply. The search never selected a move. No game or optimizer update was completed. Qwen correctly calls the board empty, then invents a previous pass. The prompt says “Last move: none.” [Observation](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/results/checks/language-greedy.json)

Sampling until Qwen stopped. The empty-board response ended naturally after 268 tokens. Qwen gave pass 97.46% before search and estimated Black’s value at -0.518. In a later batch 11/15 replies ended and 4 were still in progress at the last snapshot. The longest unfinished prefix contained 6,046 tokens. The GPU ran out of memory before the first move. No training update followed. The board was empty. Qwen invented blocks for both colors and discussed checkmate, which is not a Go rule. White’s bonus is a score adjustment. [Evidence](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-L-sample-02/experiment.md)

Piecewise decoder replay on NVIDIA GeForce RTX 5070 Laptop GPU. 4,276,224 hidden feature comparisons including repeats. All matched, including cache states. The ratio of summed median step times was 3.89× with a concurrent self-play job. This excludes prompt prefill, capture, sampling, logging, training and search. It cannot predict end-to-end speed. [Measurement](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/decode-check/experiment.md)

Piecewise decoder replay on NVIDIA GeForce RTX 5070 Laptop GPU. 20,054,016 hidden feature comparisons including repeats. All matched, including cache states. The ratio of summed median step times was 4.04× without concurrent self-play. This excludes prompt prefill, capture, sampling, logging, training and search. It cannot predict end-to-end speed. [Measurement](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/decode-check-compact/experiment.md)

At 13:26:47 UTC, 214 played positions had a median explanation of 192 tokens excluding the end marker. The longest complete input had 181 prompt tokens, 7,902 generated tokens and a cue of 3 tokens. If selected alongside a shorter answer, the two positions and their two continuations would require 32,344 padded token slots at once. Processing the long position separately requires 16,172 for it. No explanation is shortened. These are input shapes, not measured GPU memory. [Review](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/reviews/44-long-replay.md)

Before changing the schedule, 63 moves used 1,008 MCTS simulations and 680 new responses with 188,954 tokens excluding end markers. The longest response had 5,012 tokens. Counting each end marker as a draw, the average batch used 16.92% of 16 game slots. Identical requests can share a reply. This measures the workload, independently of GPU utilization. No optimizer step had occurred. [Schedule evidence](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/results/checks/language-schedule.json)

The first saved pause covered 32 moves in 16 parallel games and 512 simulations before any optimizer update. Across roots and leaves, 262 distinct prompts elicited 64,052 response tokens excluding end markers. The longest answer was 4,661 tokens. These games continue from the saved moves. [Pause evidence](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/results/checks/language-pause.json)

Reusing exact-size graphs was rejected. 60/96 changing batches matched throughout. 0 hidden features and 432 cached tensors differed across checks. The ratio of rebuilding to reuse time was 34.35× in the median pass with one step per width. The test stresses capture cost and does not measure game speed. [Initial test](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/flow-check/experiment.md)

Before the first update, 2 self-play games had finished at the scheduling check. G8, pass, pass gave Black a win by 74. E3, J4, pass, pass gave White a win by 7. In each, search found the winning second pass despite a factual mistake in Qwen’s English answer. The first pass let the opponent end the game. These are training positions and cannot establish improvement over the starting model. [Paired explanations](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-L-plain-02/experiment.md)

After 4 AdamW updates, both players used the same Qwen weights. Black on move 31 played J5. A pass would have lost by 5 points. White on move 32 played B6. A pass would have won by 7 points. Black on move 35 passed and lost by 1 point. These examples were selected after inspection. Only immediate scores are known at these decisions. [Decision replay](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/reviews/54-late-passes.md)

Reusing exact-size graphs was accepted. 96/96 changing batches matched throughout. 0 hidden features and 0 cached tensors differed across checks. The ratio of rebuilding to reuse time was 34.21× in the median pass with one step per width. The test stresses capture cost and does not measure game speed. [Report](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/flow-check-retest/experiment.md)

Padded decoder rejected. 8,852,974 of 20,193,280 hidden features differed, with 4,356 unequal cache tensors across checks. Exact-width decoder accepted. 0 of 20,193,280 hidden features differed, with 0 unequal cache tensors across checks. Step-time ratio 2.30×. Repeated teacher-forced steps only. Game time includes generation, search and other work. [Measurement](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/partition-check/experiment.md)

The stopped 12-token run reached the cutoff on 44/44 root explanations. 5/16 self-play games finished before the pause, with 0 optimizer updates. On the first empty board, Qwen gave pass 76.7% and A1 2.3%. Search visited them 4 and 2 times in 16 traversals. Self-play sampled A1. These games are excluded from later training. [Stopped run](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-L-02/experiment.md)

5/9 answers gave one legal move in the required format. 0/9 matched the move played. 2/9 reached the token limit. These selected examples measure neither playing strength nor the accuracy of the prose. [Language probe](experiments/dev-language-probe-post-A-02/experiment.md).

[How Qwen chose a move](experiments/dev-pilot-post-A-02/decisions.md) · A winning pass and a missed win with the same trained weights.

Taking the first winning second pass for Qwen would have changed 6 of 192 pilot matches and added 6 points across the scheduled games. This hypothetical total combines both checkpoints and modes. Official scores use the original moves. [Analysis protocol](reviews/10-development-values.md).

In the last block of dev-timing9-post-A-01, 160/160 opening decisions with alternatives put all 16 visits on the first move explored. The second traversal repeated that move 160/160 times with the recorded value term and 19/160 times with that term set to zero. Removing it prevented 141 repeats and introduced 0. This exploratory replay measures search behavior. It cannot establish a change in playing strength. [Positions and paired counts](experiments/dev-timing9-post-A-01/search.md).

In the last block of dev-pilot-post-A-02, 1,065/1,440 opening decisions with alternatives put all 16 visits on the first move explored. The second traversal repeated that move 1,439/1,440 times with the recorded value term and 1,435/1,440 times with that term set to zero. Removing it prevented 4 repeats and introduced 0. This exploratory replay measures search behavior. It cannot establish a change in playing strength. [Positions and paired counts](experiments/dev-pilot-post-A-02/search.md).

The earlier post-trained player lost all 8 searched games against a uniform random bot. Qwen passed on 201/270 turns with a choice (74.4%). The bot passed on 8/273 (2.9%). On Qwen’s exact positions, one independent uniform choice per turn would give 6.36 expected passes. Qwen was behind on the current area count for 173 passes. On 114 it could have captured a stone. Those counts can overlap. [Recorded choices](experiments/uniform-opponent/experiment.md) · [Test of the search rule](reviews/50-uniform.md)

Among the pilot's training positions with a legal placement, White passed on 104/1,518 turns in the first block and 920/1,476 in the last. Even in White victories in the last block, 145/247 selected White turns were passes. Search assigned pass 59.0% of visits on those turns. A win label alone would retain many passes. [Training targets](experiments/dev-pilot-post-A-02/training-passes.md).

Search predicted self-play outcomes with lower mean squared error than the network alone in 16 of 16 blocks over full games and 10 of 16 in the opening. A second pass would have won immediately in 1,160 positions. Search visited pass in 652 and the player chose it in 638. Taking the first winning second pass for either side would have changed 69 of 1,728 results. The player with that opportunity later drew 36 games and lost 33. This replay measures decisions in the recorded games. Playing strength requires separate matches. [Outcome and pass analysis](experiments/dev-pilot-post-A-02/values.md).

Across all reported blocks, 675 of 765 drawn games ended without a stone removed or a point of empty territory awarded. The separate prediction for blocks 8–16 is **supported** (519 qualifying draws among 527 observed in that window). [What determined the tied scores](reviews/14-drawn-games.md).

In the first 4 pilot blocks, 16,746 of 50,956 repeat predictions differed from the first reading of the same prompt under fixed weights. In 119 cases the two readings shared no highest-scoring legal move. Comparing each prompt with its first reading at the same batch size gave 0 differences in 31,458 repeats. These are network scores inside search. The actual player samples from visit counts. [Batch size and legal moves](reviews/13-batch-timing.md).

A checkpoint write failed in block 2 of dev-pilot-post-A-02. We repeated 48 updates on the same positions in the same order. The highest-scoring legal move differed on 96 of 3,072 positions (3.125%). Only the resumed updates feed the next player. This measures sensitivity during training. [Restart analysis and time cost](reviews/08-recovery.md).

The initial post-trained player met the fixed-batch criteria after 128 updates on 4 positions. The largest policy KL was 5.801e-05 nats and the largest absolute outcome error was 0.0003008. These positions were used for training. The test measures memorization. [Fixed-batch diagnostic](experiments/fixed-batch/experiment.md).

[Checkpoint matches by opening, color and mode](experiments/head-to-head/experiment.md) · [Interpretation](experiments/head-to-head/learnings.md).
<!-- end status -->

[Live run instructions](../docs/reproduce.md) · [Frozen evidence](../results/study.json) · [Experiment history](experiments/experiments.md)

## Milestones recorded during development

These are dated notes. See the [verified status](#latest-verified-status) and [operating history](#operating-history) for subsequent observations.

### 26 December 2026 · Post-trained Qwen timing

The [full test record](../results/checks/timing-tests.json) and [timing review](reviews/dev-timing9-post-A-01.md) cover the first real games. The board and block budget were selected by throughput before inspecting game scores. The planned next steps were a public checkpoint reload, a [prospective runtime comparison](amendments.md) and a fresh post-trained pilot. Each uses development data. The local worker is checked during long runs, with the most recent snapshots below. No fixed opponent has been used for a strength claim.

### 26 December 2026 · Independent reload and inference check

The [public checkpoint and raw data](../results/checks/public-timing.json) passed a signed-out reload and loss reconstruction. [Graph replay failed the equality check](reviews/03-execution.md) before any timing comparison. The first post-trained pilot therefore used fresh weights with ordinary execution. The [timing scenarios](runs.md#board-and-training-volume) exclude evaluation and publication overhead. During training check saved progress at intervals of several minutes, and update projections when full blocks are available.

### 26 December 2026 · Post-trained pilot

The [main development player](../src/go_study/phases.py) started from the released post-trained weights with a new seed, following the [public preflight](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/pull/34). No timing updates were carried over. The [live monitor](../docs/reproduce.md#local-dashboard) displays search, completed blocks, updates and the last recovery point. The public [operating history](#operating-history) gives dated counts without interim game scores. The first independent match panel is scheduled after training and publication.

### 26 December 2026 · Replay of the opening search

The [timing game analysis](experiments/dev-timing9-post-A-01/search.md) distinguishes repeated visits to the same edge from a shortage of legal moves. The [published trace](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/blob/ea6bd114d92d53da99d85ae8a61f9d64de73f214/runs/dev-timing9-post-A-01/opening-search.jsonl.zst) reproduced the opening searches after a signed-out download. [Verification procedure](../docs/audit.md#replay-a-search-without-loading-qwen) · [Code and test record](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/pull/37) · [Interactive comparison](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#searchReplay).

### 27 December 2026 · Training recovery and repeated predictions

After a [checkpoint write failure](reviews/08-recovery.md), the pilot resumed from verified files on a healthy local volume. Only the retained updates enter training. The [pilot outcome analysis](experiments/dev-pilot-post-A-02/values.md) distinguishes estimates over full games from those in the opening. The [prediction replay](reviews/13-batch-timing.md) uses the first released prefix to check whether the same inputs always received the same scores. We kept the original inference procedure. [Software checks](../results/checks/batch-trace-tests.json) and [monitoring instructions](../docs/reproduce.md#local-dashboard) accompany the records. The next check is at the next completed block or within several minutes if the block lasts longer.

### 27 December 2026 · First full training release and search evaluation

The [post-trained pilot](reviews/dev-pilot-post-A-02.md) completed the full self-play schedule. Its [starting, first-block and final weights](https://huggingface.co/BurnyCoder/qwen-go-selfplay-dev-post-a/tree/a05f74d3275155658f25f36a9abde421c5746849/dev-pilot-post-A-02) and [training records](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/tree/7d8d2adffc635111df073ae2df51c3b9c5864522/runs/dev-pilot-post-A-02) were public before matches began. Replaying those public files reproduced the [loss audit](../docs/audit.md), [restart comparison](reviews/08-recovery.md), [opening visits](experiments/dev-pilot-post-A-02/search.md) and [draw analysis](reviews/14-drawn-games.md). The [evaluation](../src/go_study/evaluation.py) started with search enabled on the starting player. Check the live worker every few minutes during long games. The [pass and duration analysis](reviews/15-early-passes.md) keeps both colors visible. Complete, verified matches precede the [fixed-batch diagnostic](reviews/07-fixed-batch.md) and then the [Base comparison](runs.md#development-before-the-study-lock).

### 27 December 2026 · Reading a partial evaluation

The [public snapshot](../results/progress.json) records the current checkpoint, opponent, batch completion count, sample time and device readings. Partial batches supply no public score. The [live monitor](../docs/reproduce.md) follows the local journal between releases. The [two evaluation time scenarios](../docs/audit.md#time-and-resource-estimates) use complete pilot timings and account for the extra interim checks in the [register](../protocol/jobs.csv). The [tests](../results/checks/public-progress-tests.json) cover missing timings, incomplete releases and the mobile display.

### 27 December 2026 · Matched opponents and direct checkpoint comparison

The [fixed opponents](experiments/dev-pilot-post-A-02/experiment.md#matched-evaluation) left both players at the bottom of the primary panel. The separate [head-to-head matches](experiments/head-to-head/experiment.md) favored the original checkpoint in both modes. The decrease in [self-play loss](experiments/dev-pilot-post-A-02/experiment.md#fitting-the-policy-and-value) did not predict an improvement here. [Independent review](reviews/dev-pair-post-A-02.md) · [Interactive results](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#headToHead). The next check isolates fitting a small fixed sample before changing the starting decoder.

### 27 December 2026 · Fixed training examples

The [memorization check](experiments/fixed-batch/experiment.md) met the [criteria set before training](reviews/07-fixed-batch.md). This rules out a complete failure to fit the selected training examples. It does not show generalization to other positions. The [independent review](reviews/dev-fit-post-A-02.md) describes the source games and the limits of this check. The separate Base run starts from the original Base release, with new Go parameters and its own self-play.

### 27 December 2026 · Base begins its own searched self-play

After verifying the [public post-trained results](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/pull/59), the next player started from [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base). Its [published training schedule](runs.md#development-before-the-study-lock) uses a full block of search-guided self-play. Check the [dated snapshots](../results/progress.json) during training. After publication compare each trained checkpoint to its own starting weights under [equal search](runs.md#head-to-head-priority). Keep the original fixed-opponent comparison as a separate task.

## Operating history

[Recorded snapshots](../results/progress.json) · [Capture and estimates](../src/go_study/progress.py) · [Local monitor](../docs/reproduce.md#local-dashboard)

These are dated observations of the worker. They exclude scores, targets and game outcomes. An update is a parameter optimization step. A block ends when all selected positions have been used. Compare the block counts to the [registered timing and training schedule](preregistration.md#pilot-and-final-lock).

<!-- begin history -->
| Observation (UTC) | Elapsed min | GPU % | GPU W | GPU Wh | VRAM MiB | Peak MiB | CPU % | RAM GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026-12-27 21:20:50 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates, 6/16 games entering move 54 in the current batch · in progress. At the 21:20:01 UTC save for this block, 10/16 games had ended, with 528 moves and 8,448 simulations across all started games. | 10.7 | 68 | 59.004 | 9.72 | 4647.8 | 6642.5 | 47.7 | 19.923 |
| 2026-12-27 21:16:58 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates, 6/16 games entering move 53 in the current batch · in progress. At the 17:19:24 UTC save for this block, 10/16 games had ended, with 492 moves and 7,872 simulations across all started games. | 6.9 | 19 | 55.589 | 6.0255 | 4864.1 | 6642.5 | 39.6 | 19.778 |
| 2026-12-27 17:19:30 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates, 6/16 games entering move 48 in the current batch · in progress. At the 17:19:24 UTC save for this block, 10/16 games had ended, with 492 moves and 7,872 simulations across all started games. | 220.4 | 72 | 59.398 | 208.832 | 3146.7 | 8062.8 | 60.9 | 20.688 |
| 2026-12-27 16:54:20 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates, 7/16 games entering move 37 in the current batch · in progress. At the 16:50:09 UTC save for this block, 9/16 games had ended, with 414 moves and 6,624 simulations across all started games. | 195.2 | 85 | 58.689 | 184.3165 | 4648.5 | 8062.8 | 35.0 | 21.21 |
| 2026-12-27 16:50:45 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates, 7/16 games entering move 36 in the current batch · in progress. At the 16:50:09 UTC save for this block, 9/16 games had ended, with 414 moves and 6,624 simulations across all started games. | 191.7 | 60 | 53.55 | 180.8497 | 3437.0 | 8062.8 | 28.7 | 20.659 |
| 2026-12-27 16:49:21 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates, 8/16 games entering move 35 in the current batch · in progress. At the 16:41:27 UTC save for this block, 7/16 games had ended, with 390 moves and 6,240 simulations across all started games. | 190.3 | 48 | 58.888 | 179.4844 | 2899.0 | 8062.8 | 30.0 | 20.723 |
| 2026-12-27 16:06:26 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates, 11/16 games entering move 23 in the current batch · in progress. At the 16:00:59 UTC save for this block, 5/16 games had ended, with 276 moves and 4,416 simulations across all started games. | 147.4 | 87 | 59.375 | 137.4439 | 5005.6 | 8062.8 | 26.2 | 20.288 |
| 2026-12-27 15:55:26 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates, 11/16 games entering move 20 in the current batch · in progress. At the 15:50:37 UTC save for this block, 5/16 games had ended, with 254 moves and 4,064 simulations across all started games. | 136.3 | 68 | 58.317 | 126.6434 | 2868.2 | 8062.8 | 26.4 | 20.076 |
| 2026-12-27 15:31:08 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates, 13/16 games entering move 14 in the current batch · in progress. At the 15:28:54 UTC save for this block, 5/16 games had ended, with 188 moves and 3,008 simulations across all started games. | 112.0 | 71 | 57.641 | 102.9192 | 2782.5 | 8062.8 | 34.0 | 20.077 |
| 2026-12-27 15:11:52 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates, 13/16 games entering move 10 in the current batch · in progress. At the 15:05:06 UTC save for this block, 3/16 games had ended, with 123 moves and 1,968 simulations across all started games. | 92.8 | 82 | 59.768 | 84.1064 | 3691.0 | 8062.8 | 23.1 | 20.007 |
| 2026-12-27 14:48:55 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates, 13/16 games entering move 5 in the current batch · in progress. At the 14:48:09 UTC save for this block, 3/16 games had ended, with 71 moves and 1,136 simulations across all started games. | 69.8 | 77 | 58.615 | 61.5842 | 3748.6 | 8062.8 | 28.6 | 19.908 |
| 2026-12-27 14:34:35 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates, 16/16 games entering move 2 in the current batch · in progress. | 55.5 | 83 | 59.227 | 47.5047 | 3682.7 | 8062.8 | 33.0 | 19.846 |
| 2026-12-27 14:28:36 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates · in progress. | 49.5 | 18 | 56.779 | 41.6213 | 2879.6 | 8062.8 | 20.7 | 19.583 |
| 2026-12-27 14:18:33 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 0/2 blocks saved, 1 optimizer update · in progress. | 39.5 | 28 | 39.246 | 35.0241 | 8055.7 | 8055.8 | 30.8 | 20.482 |
| 2026-12-27 14:00:40 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 0/2 blocks saved, 0 optimizer updates, 1/16 games entering move 36 in the current batch · in progress. At the 13:55:44 UTC save for this block, 15/16 games had ended, with 270 moves and 4,320 simulations across all started games. | 21.6 | 69 | 59.075 | 20.398 | 2722.5 | 4282.5 | 32.5 | 18.744 |
| 2026-12-27 13:49:38 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 0/2 blocks saved, 0 optimizer updates, 3/16 games entering move 27 in the current batch · in progress. At the 13:47:41 UTC save for this block, 13/16 games had ended, with 258 moves and 4,128 simulations across all started games. | 10.6 | 62 | 57.669 | 9.7602 | 3380.5 | 4062.5 | 27.5 | 18.689 |
| 2026-12-27 13:35:51 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 0/2 blocks saved, 0 optimizer updates · paused. At the 13:35:51 UTC save for this block, 11/16 games had ended, with 237 moves and 3,792 simulations across all started games. | 53.3 | 72 | 59.572 | 51.218 | 3363.8 | 5607.2 | 28.0 | 18.67 |
| 2026-12-27 13:21:23 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 0/2 blocks saved, 0 optimizer updates, 9/16 games entering move 15 in the current batch · in progress. At the 13:17:55 UTC save for this block, 7/16 games had ended, with 188 moves and 3,008 simulations across all started games. | 38.8 | 73 | 55.592 | 37.3589 | 3384.5 | 5607.2 | 31.4 | 18.612 |
| 2026-12-27 12:53:01 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 0/2 blocks saved, 0 optimizer updates, 14/16 games entering move 6 in the current batch · in progress. At the 12:51:48 UTC save for this block, 3/16 games had ended, with 91 moves and 1,456 simulations across all started games. | 10.4 | 82 | 58.732 | 9.7753 | 3745.2 | 5607.2 | 31.1 | 19.138 |
| 2026-12-27 12:46:25 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 0/2 blocks saved, 0 optimizer updates · in progress. | 3.9 | 75 | 59.41 | 3.2813 | 2871.3 | 4179.3 | 50.3 | 18.555 |
| 2026-12-27 12:44:21 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 0/2 blocks saved, 0 optimizer updates · in progress. | 1.8 | 83 | 58.595 | 1.306 | 3541.7 | 3857.7 | 15.8 | 18.031 |
| 2026-12-27 12:19:31 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 0/2 blocks saved, 0 optimizer updates · paused. | 15.2 | 96 | 60.616 | 12.9966 | 3067.5 | 4134.8 | 15.9 | 17.682 |
| 2026-12-27 11:48:59 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 0/2 blocks saved, 0 optimizer updates · paused. | 16.4 | 96 | 60.449 | 10.6956 | 3194.7 | 4197.2 | 13.0 | 18.058 |
| 2026-12-27 11:40:36 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 0/2 blocks saved, 0 optimizer updates, 16/16 games entering move 1 in the current batch · in progress. | 8.0 | 26 | 38.483 | 4.8057 | 2493.9 | 4197.2 | 31.3 | 18.403 |
| 2026-12-27 11:39:11 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 0/2 blocks saved, 0 optimizer updates, 16/16 games entering move 1 in the current batch · in progress. | 6.6 | 33 | 37.121 | 3.8547 | 2852.0 | 3595.1 | 41.4 | 18.672 |
| 2026-12-27 11:36:22 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 0/2 blocks saved, 0 optimizer updates, 16/16 games entering move 1 in the current batch · in progress. | 3.8 | 8 | 31.044 | 2.0802 | 2401.1 | 3595.1 | 38.7 | 18.946 |
| 2026-12-27 11:12:08 UTC · dev-language-post-L-sample-02 · 9×9 training with 16-simulation search, 0/2 blocks saved, 0 optimizer updates · stopped with error. | 20.1 | 30 | 9.983 | 10.7184 | 8101.1 | 8141.5 | 35.4 | 30.319 |
| 2026-12-27 11:08:27 UTC · dev-language-post-L-sample-02 · 9×9 training with 16-simulation search, 0/2 blocks saved, 0 optimizer updates · in progress. | 16.4 | 47 | 27.414 | 8.6881 | 8123.4 | 8141.5 | 36.2 | 29.399 |
| 2026-12-27 10:56:51 UTC · dev-language-post-L-sample-02 · 9×9 training with 16-simulation search, 0/2 blocks saved, 0 optimizer updates · in progress. | 4.8 | 16 | 31.279 | 2.2145 | 3051.1 | 3051.1 | 29.9 | 21.81 |
| 2026-12-27 10:16:35 UTC · dev-language-post-L-02 · 9×9 training with 16-simulation search, 0/2 blocks saved, 0 optimizer updates · paused. | 2.6 | 14 | 27.653 | 1.1278 | 3385.1 | 3385.1 | 25.6 | 21.521 |
| 2026-12-27 09:02:07 UTC · dev-match-base · 9×9 DIRECT evaluation, final checkpoint vs start, 64/64 games recorded · finished. | 83.2 | 0 | 2.814 | 59.3641 | 3885.1 | 5724.2 | 0.0 | 20.373 |
| 2026-12-27 08:53:09 UTC · dev-match-base · 9×9 DIRECT evaluation, final checkpoint vs start, 32/64 games recorded · in progress. | 74.3 | 90 | 58.069 | 52.9041 | 3885.1 | 3885.1 | 31.5 | 20.256 |
| 2026-12-27 08:49:46 UTC · dev-match-base · 9×9 PUCT evaluation, final checkpoint vs start, 16/64 games recorded · in progress. | 70.9 | 8 | 25.501 | 50.4166 | 3885.1 | 3885.1 | 31.0 | 20.642 |
| 2026-12-27 08:30:43 UTC · dev-match-base · 9×9 PUCT evaluation, final checkpoint vs start, 16/64 games recorded · in progress. | 51.9 | 65 | 56.927 | 39.2256 | 3885.1 | 3885.1 | 31.7 | 20.212 |
| 2026-12-27 08:15:35 UTC · dev-match-base · 9×9 PUCT evaluation, final checkpoint vs start · in progress. | 36.7 | 11 | 28.825 | 28.1401 | 3877.1 | 3877.1 | 37.6 | 20.753 |
| 2026-12-27 08:00:40 UTC · dev-match-base · 9×9 PUCT evaluation, final checkpoint vs start · in progress. | 21.8 | 22 | 40.348 | 19.4768 | 3873.1 | 3873.1 | 60.5 | 20.67 |
| 2026-12-27 07:49:50 UTC · dev-match-base · 9×9 PUCT evaluation, final checkpoint vs start · in progress. | 11.0 | 94 | 58.98 | 10.3083 | 3869.1 | 3869.1 | 30.4 | 20.278 |
| 2026-12-27 07:45:28 UTC · dev-match-base · 9×9 PUCT evaluation, final checkpoint vs start · in progress. | 6.6 | 88 | 58.583 | 6.0435 | 3869.1 | 3869.1 | 26.4 | 20.085 |
| 2026-12-27 07:35:28 UTC · dev-control-base-A-03 · 9×9 training with 16-simulation search, 1/1 blocks saved, 48/48 optimizer updates · finished. | 62.6 | 15 | 32.588 | 43.9216 | 2139.1 | 4085.1 | 17.2 | 20.584 |
| 2026-12-27 07:26:21 UTC · dev-control-base-A-03 · 9×9 training with 16-simulation search, 0/1 blocks saved, 0/48 optimizer updates, 2,717 collected for a 3,072-position sample in this block, 1/16 games entering move 512 in the current batch · in progress. | 53.5 | 8 | 25.805 | 38.84 | 2371.1 | 2380.8 | 37.0 | 20.1 |
| 2026-12-27 07:24:17 UTC · dev-control-base-A-03 · 9×9 training with 16-simulation search, 0/1 blocks saved, 0/48 optimizer updates, 2,717 collected for a 3,072-position sample in this block, 1/16 games entering move 482 in the current batch · in progress. | 51.5 | 7 | 25.365 | 37.9587 | 2371.1 | 2380.8 | 40.3 | 20.148 |
| 2026-12-27 07:11:15 UTC · dev-control-base-A-03 · 9×9 training with 16-simulation search, 0/1 blocks saved, 0/48 optimizer updates, 2,717 collected for a 3,072-position sample in this block, 4/16 games entering move 290 in the current batch · in progress. | 38.4 | 18 | 36.287 | 31.4913 | 2371.1 | 2380.8 | 38.9 | 20.042 |
| 2026-12-27 07:03:14 UTC · dev-control-base-A-03 · 9×9 training with 16-simulation search, 0/1 blocks saved, 0/48 optimizer updates, 2,717 collected for a 3,072-position sample in this block, 11/16 games entering move 172 in the current batch · in progress. | 30.4 | 41 | 55.419 | 26.1943 | 2371.1 | 2380.8 | 48.3 | 19.97 |
| 2026-12-27 06:51:22 UTC · dev-control-base-A-03 · 9×9 training with 16-simulation search, 0/1 blocks saved, 0/48 optimizer updates, 2,717 collected for a 3,072-position sample in this block, 16/16 games entering move 2 in the current batch · in progress. | 18.5 | 74 | 56.552 | 14.6427 | 2371.1 | 2371.1 | 28.0 | 19.827 |
| 2026-12-27 06:35:19 UTC · dev-control-base-A-03 · 9×9 training with 16-simulation search, 0/1 blocks saved, 0/48 optimizer updates · in progress. | 2.5 | 72 | 59.163 | 2.1202 | 2357.1 | 2357.1 | 38.7 | 19.938 |
| 2026-12-27 06:17:34 UTC · dev-pair-post-A-02 · 9×9 DIRECT evaluation, final checkpoint vs start, 64/64 games recorded · finished. | 6.5 | 0 | 2.87 | 5.2878 | 3885.1 | 3885.1 | 0.0 | 20.319 |
| 2026-12-27 06:05:00 UTC · dev-pilot-post-A-02 · 9×9 DIRECT evaluation, final checkpoint vs kata64, 192/192 games recorded · finished. | 57.6 | 0 | 5.052 | 35.6257 | 2402.2 | 2402.2 | 60.0 | 21.215 |
| 2026-12-27 05:45:44 UTC · dev-pilot-post-A-02 · 9×9 PUCT evaluation, final checkpoint vs uct, 56/192 games recorded · in progress. | 38.3 | 18 | 35.064 | 24.0291 | 2402.2 | 2402.2 | 36.7 | 20.772 |
| 2026-12-27 05:44:06 UTC · dev-pilot-post-A-02 · 9×9 PUCT evaluation, final checkpoint vs tactical, 48/192 games recorded · in progress. | 36.7 | 7 | 25.623 | 22.9475 | 2402.2 | 2402.2 | 30.5 | 20.26 |
| 2026-12-27 05:21:22 UTC · dev-pilot-post-A-02 · 9×9 PUCT evaluation, 16/192 games recorded · in progress. | 14.0 | 16 | 32.324 | 8.6036 | 2181.1 | 2181.1 | 27.8 | 19.4 |
| 2026-12-27 04:58:35 UTC · dev-pilot-post-A-02 · 9×9 training with 16-simulation search, 16/16 blocks saved, 768/768 optimizer updates · finished. | 281.2 | 12 | 33.892 | 228.0723 | 2139.1 | 4186.0 | 36.8 | 19.717 |
| 2026-12-27 03:45:19 UTC · dev-pilot-post-A-02 · 9×9 training with 16-simulation search, 12/16 blocks saved, 576/768 optimizer updates, 392 collected for a 3,072-position sample in this block · in progress. | 207.9 | 94 | 59.153 | 168.1402 | 4175.1 | 4186.0 | 31.8 | 19.586 |
| 2026-12-27 02:31:56 UTC · dev-pilot-post-A-02 · 9×9 training with 16-simulation search, 8/16 blocks saved, 384/768 optimizer updates · in progress. | 134.5 | 95 | 58.665 | 107.8127 | 4175.1 | 4175.1 | 31.0 | 19.49 |
| 2026-12-27 01:52:46 UTC · dev-pilot-post-A-02 · 9×9 training with 16-simulation search, 6/16 blocks saved, 288/768 optimizer updates · in progress. | 95.4 | 72 | 58.655 | 75.4482 | 4175.1 | 4175.1 | 43.5 | 19.48 |
| 2026-12-27 01:10:52 UTC · dev-pilot-post-A-02 · 9×9 training with 16-simulation search, 4/16 blocks saved, 192/768 optimizer updates · in progress. | 53.5 | 75 | 58.925 | 41.4919 | 4175.1 | 4175.1 | 26.2 | 19.513 |
| 2026-12-27 01:04:35 UTC · dev-pilot-post-A-02 · 9×9 training with 16-simulation search, 3/16 blocks saved, 148/768 optimizer updates, 3,140 collected for a 3,072-position sample in this block · in progress. | 47.2 | 21 | 40.403 | 37.3726 | 4175.1 | 4175.1 | 26.6 | 19.377 |
| 2026-12-27 00:42:29 UTC · dev-pilot-post-A-02 · 9×9 training with 16-simulation search, 2/16 blocks saved, 96/768 optimizer updates, 2,284 collected for a 3,072-position sample in this block · in progress. | 25.1 | 15 | 33.347 | 19.6026 | 4175.1 | 4175.1 | 34.1 | 19.887 |
| 2026-12-27 00:30:25 UTC · dev-pilot-post-A-02 · 9×9 training with 16-simulation search, 2/16 blocks saved, 96/768 optimizer updates, 1,061 collected for a 3,072-position sample in this block · in progress. | 13.0 | 96 | 59.035 | 9.3064 | 4175.1 | 4175.1 | 36.3 | 19.341 |
| 2026-12-27 00:10:18 UTC · dev-pilot-post-A-02 · 9×9 training with 16-simulation search, 1/16 blocks saved, 60/768 optimizer updates, 4,386 collected for a 3,072-position sample in this block · in progress. | 56.8 | 13 | 37.814 | 44.5043 | 4085.1 | 4085.1 | 34.7 | 19.388 |
| 2026-12-26 23:55:25 UTC · dev-pilot-post-A-02 · 9×9 training with 16-simulation search, 1/16 blocks saved, 48/768 optimizer updates, 1,457 collected for a 3,072-position sample in this block · in progress. | 41.9 | 20 | 36.602 | 34.7231 | 4085.1 | 4085.1 | 26.4 | 19.477 |
| 2026-12-26 23:50:30 UTC · dev-pilot-post-A-02 · 9×9 training with 16-simulation search, 1/16 blocks saved, 48 optimizer updates, 1,457 collected for a 3,072-position sample in this block · in progress. | 37.0 | 97 | 58.393 | 30.268 | 4085.1 | 4085.1 | 33.7 | 19.398 |
| 2026-12-26 23:31:57 UTC · dev-pilot-post-A-02 · 9×9 training with 16-simulation search, 0/16 blocks saved, 0 optimizer updates, 2,005 collected for a 3,072-position sample in this block · in progress. | 18.5 | 40 | 52.35 | 16.1285 | 2371.1 | 2371.1 | 39.2 | 19.621 |
| 2026-12-26 23:25:21 UTC · dev-pilot-post-A-02 · 9×9 training with 16-simulation search, 0/16 blocks saved, 0 optimizer updates, 2,005 collected for a 3,072-position sample in this block · in progress. | 11.8 | 97 | 58.417 | 9.7762 | 2371.1 | 2371.1 | 32.0 | 19.04 |
| 2026-12-26 23:24:49 UTC · dev-pilot-post-A-02 · 9×9 training with 16-simulation search, 0/16 blocks saved, 0 optimizer updates · in progress. | 11.3 | 7 | 25.204 | 9.2972 | 2371.1 | 2371.1 | 30.0 | 18.946 |
| 2026-12-26 23:19:26 UTC · dev-pilot-post-A-02 · 9×9 training with 16-simulation search, 0/16 blocks saved, 0 optimizer updates · in progress. | 5.9 | 96 | 58.794 | 5.5325 | 2359.1 | 2359.1 | 28.4 | 18.579 |
| 2026-12-26 23:01:06 UTC · dev-timing9-post-A-01 · 9×9 timing with 16-simulation search, 3/3 blocks saved, 82 optimizer updates · finished. | 45.1 | 18 | 35.049 | 33.8088 | 2139.1 | 4653.2 | 31.8 | 18.579 |
| 2026-12-26 22:48:04 UTC · dev-timing9-post-A-01 · 9×9 timing with 16-simulation search, 2/3 blocks saved, 57 optimizer updates · in progress. | 32.0 | 95 | 59.396 | 24.0003 | 4085.1 | 4653.2 | 41.2 | 19.52 |
| 2026-12-26 22:33:20 UTC · dev-timing9-post-A-01 · 9×9 timing with 16-simulation search, 1/3 blocks saved, 33 optimizer updates · in progress. | 17.3 | 78 | 58.748 | 13.2004 | 4235.4 | 4653.2 | 44.0 | 21.156 |
| 2026-12-26 22:30:14 UTC · dev-timing9-post-A-01 · 9×9 timing with 16-simulation search, 0/3 blocks saved, 13 optimizer updates · in progress. | 14.2 | 16 | 38.394 | 11.1938 | 4208.8 | 4653.2 | 52.4 | 21.669 |
| 2026-12-26 22:23:55 UTC · dev-timing9-post-A-01 · 9×9 timing with 16-simulation search, 0/3 blocks saved, 0 optimizer updates · in progress. | 7.9 | 61 | 58.281 | 6.7316 | 2359.1 | 2359.1 | 23.6 | 18.062 |
<!-- end history -->

Elapsed time, estimated watt-hours and peak device memory refer to the current process interval and reset on restart. Do not sum successive readings. [NVML](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html) samples the whole GPU. [psutil](https://psutil.readthedocs.io/stable/) measures CPU and RAM across the host. Electricity prices and non-GPU energy are unavailable. Model scores enter the report only after the raw games pass verification.

## Historical notes before training

These notes preserve what was known at each step. For current results see the [latest status](#latest-verified-status).

### 26 December 2026 · Rehearsal

Completed the [independent runtime review](reviews/02-runtime.md) and [model-free checks](../results/rehearsal.json). A faulty UCT chain traversal stalled the initial test. The regression and comparison with the Python referee passed after the repair. Next is a public preflight release before the first MCTS decision by post-trained Qwen.

### 26 December 2026 · Registration

The three [reviews](literature-review.md), [plan](plan.md), [prospective protocol](preregistration.md) and [ordered assignment list](../protocol/jobs.csv) are ready. All scores are pending. No pilot, training or evaluation has run. The two original Qwen checkpoints are listed in the [public collection](https://huggingface.co/collections/BurnyCoder/learning-go-through-self-play-and-mcts-with-qwen-6b302d537f2cb348ec982765).

| Work | Complete | Remaining |
|---|---:|---:|
| Initial study runs | 0 | 60 |
| Deferred study runs | 0 | 120 |
| Training and evaluation releases | 0 | 360 |

Next comes the design audit, followed by implementation, tests and a public preflight release. Post-trained A will run first and Base A second. See [run assumptions](runs.md#pilot-cost-and-timing) for hardware and the conditional duration. Actual compute and time are unknown. No cloud charges or training resource use have been incurred. No wait is scheduled during implementation.

### 26 December 2026 · Core implementation

The [design review](reviews/01-design.md), [referee](../src/go_study/go.py), [search](../src/go_study/search.py), [Qwen wrapper](../src/go_study/model.py), [reinforcement learning loop](../src/go_study/training.py) and their test specifications are on GitHub. Validation is pending. Work continues on fixed opponents, match statistics, release tools and public reporting. Both pinned releases have been downloaded. No inference, GPU training, evaluation costs or measured rates yet. [Search will run first](amendments.md) on post-trained A. The 60 initial and 120 later assignments remain pending.
