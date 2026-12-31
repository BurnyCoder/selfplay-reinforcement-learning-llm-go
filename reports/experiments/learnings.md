# Lessons and unresolved questions

The [independent replay](../reviews/independent-go-search.md) separates the value assigned to a pass from how visits determine the chosen move. A correctly scored losing pass can still be sampled or have the most visits. The [CPU prediction check](../reviews/independent-readout.md) holds each explanation fixed, so it leaves the effect of changing the explanation unresolved. The differences remain **Unverified** because the [saved comparison](../../results/checks/cpu-readout.json) lacks the full CPU predictions.

## What prior work establishes

[AlphaZero](https://arxiv.org/pdf/1712.01815#page=3) gives a way to reinforce complete games through policy and value updates. [Gumbel AlphaZero](https://openreview.net/forum?id=bERaNdoegnO) targets policy improvement under limited search. [LoGos](../literature-review.md) motivates keeping expert data separate from pure self-play. None establishes that these checkpoints will improve at our budget. A fixed primary score and an independent-seed analysis constrain what we can claim.

## What the rehearsal found

An adjacent enemy chain extending beyond a move's immediate neighborhood could stop the native classical search from making progress. Inspecting the remaining frontier showed that toggling previously absent points added distant stones. Removing inspected points monotonically fixes the problem without a playout cutoff. The [regression](../../tests/test_opponents.py) and [scripted test record](../../results/rehearsal.json) document the repair. The [runtime review](../reviews/02-runtime.md) explains why scripted evidence cannot answer the research question.

## An evaluation consistency gap caught before match play

The original freeze operation rechecked the individual scores, then trusted the stored changes and opening sensitivity calculations. A [deliberately corrupted summary](../../tests/test_audit_matches.py) passed that incomplete check. Recomputing both the primary and restricted panels, comparing their changes, and checking the [opponent records](../../docs/audit.md#verify-match-summaries-separately) closed the gap before any Qwen match. This did not change the study metric or any observed result.

## What the real timing games show

The [block records](dev-timing9-post-A-01/experiment.md#training-blocks) show that the set of moves visited at each root narrowed as training proceeded. This can make a policy easier to fit even if it plays worse. The [timing review](../reviews/dev-timing9-post-A-01.md) separates this risk from evidence of actual parameter updates. The next comparison uses an independently initialized player and fixed development openings.

## Run notes

<!-- begin runs -->
The [primary setup](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/language-protocol.md) trains post-trained Qwen with a reason before the two token distributions. It has no new Go output layers. Earlier timings omit language generation and cannot predict its cost.

### Follow-up results against the starting weights

Wins, draws and losses refer to the trained player. A draw earns half a point. Each new pair uses both colors on the same board. Only a repeat uses the reserved openings.

| Trained checkpoint | Updates | Searched W/D/L | Points | Direct W/D/L | Points |
|---|---:|---:|---:|---:|---:|
| [Base, first block](dev-match-base/experiment.md) | 48 | 11/0/21 | 11/32 | 1/0/31 | 1/32 |

[Primary language player](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-L-plain-02/experiment.md) · Primary language experiment · 2026-12-27 22:17:04 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates · postponed. At the 22:15:42 UTC save for this block, 15/16 games had ended, with 596 moves and 9,536 simulations across all started games. After Windows restarted, the second block resumed with all 4 updates and 492 saved moves intact. Of 12 decisions replayed after that save, 11 had identical histories. The generated text changed on 0 of those positions, visits changed on 3 and the played move changed on 1. Only the resumed games supply targets. A later worker resumed from 528 saved moves, with 4 updates intact. On 21 identical histories, 0 answers, 5 visit distributions and 0 played moves changed. Across 6 recorded training intervals through 2026-12-27 22:17:04 UTC, the meter covered 5.87 hours. Estimated whole-GPU energy was 325.43 Wh and sampled peak VRAM was 8,063 MiB. These readings include other GPU use and exclude CPU power and gaps between processes.

[Written move scores and value](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-N-digits-02/experiment.md) · Postponed. Numeric experiment · training and matched results pending.

[Learning from pass outcomes](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-S-terminal-02/experiment.md) · Postponed. Conditional training on proven pass outcomes · starts only after a failed searched majority against the starting Qwen in either primary panel. CPU check on the primary player’s first 284 positions. 124 policy targets would change. At 95 positions, search tried a pass that would allow the opponent to win by passing. At 29 others a second pass would lose, and at 12 it would win. The two checks agreed on all 256 sampled positions, including repeats. This check made no network updates and measured no wins.

Block one used the starting player. It played 16 games and searched 284 turns with 4,544 simulations. Replies to 3,450 distinct root and leaf prompts, counted once each, contained 1,161,911 tokens, median 188, longest 7,902, excluding end markers. Qwen favored the mover on 280/284 turns. Mean squared error on the final result was 1.619 for the network, 1.024 for the average search return and 1.000 for a constant zero prediction. Then 4 AdamW steps on 256 replay draws (171 distinct turns) changed 30/30 LoRA modules. This verifies an update. Strength needs separate games. [Evidence](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-L-plain-02/experiment.md#first-block)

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

After 4 AdamW updates, both players used the same Qwen weights. Black on move 31 played J5. A pass would have lost by 5 points. White on move 32 played B6. A pass would have won by 7 points. Black on move 35 passed and lost by 1 point. These examples were selected after inspection. The comparisons give the immediate result of passing. They do not predict who wins if play continues. [Decision replay](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/reviews/54-late-passes.md)

Reusing exact-size graphs was accepted. 96/96 changing batches matched throughout. 0 hidden features and 0 cached tensors differed across checks. The ratio of rebuilding to reuse time was 34.21× in the median pass with one step per width. The test stresses capture cost and does not measure game speed. [Report](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/flow-check-retest/experiment.md)

Padded decoder rejected. 8,852,974 of 20,193,280 hidden features differed, with 4,356 unequal cache tensors across checks. Exact-width decoder accepted. 0 of 20,193,280 hidden features differed, with 0 unequal cache tensors across checks. Step-time ratio 2.30×. Repeated teacher-forced steps only. Game time includes generation, search and other work. [Measurement](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/partition-check/experiment.md)

The stopped 12-token run reached the cutoff on 44/44 root explanations. 5/16 self-play games finished before the pause, with 0 optimizer updates. On the first empty board, Qwen gave pass 76.7% and A1 2.3%. Search visited them 4 and 2 times in 16 traversals. Self-play sampled A1. These games are excluded from later training. [Stopped run](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-L-02/experiment.md)

5/9 answers gave one legal move in the required format. 0/9 matched the move played. 2/9 reached the token limit. These selected examples measure neither playing strength nor the accuracy of the prose. [Language probe](dev-language-probe-post-A-02/experiment.md).

[How Qwen chose a move](dev-pilot-post-A-02/decisions.md) · A winning pass and a missed win with the same trained weights.

Taking the first winning second pass for Qwen would have changed 6 of 192 pilot matches and added 6 points across the scheduled games. This hypothetical total combines both checkpoints and modes. Official scores use the original moves. [Analysis protocol](../reviews/10-development-values.md).

In the last block of dev-timing9-post-A-01, 160/160 opening decisions with alternatives put all 16 visits on the first move explored. The second traversal repeated that move 160/160 times with the recorded value term and 19/160 times with that term set to zero. Removing it prevented 141 repeats and introduced 0. This exploratory replay measures search behavior. It cannot establish a change in playing strength. [Positions and paired counts](dev-timing9-post-A-01/search.md).

In the last block of dev-pilot-post-A-02, 1,065/1,440 opening decisions with alternatives put all 16 visits on the first move explored. The second traversal repeated that move 1,439/1,440 times with the recorded value term and 1,435/1,440 times with that term set to zero. Removing it prevented 4 repeats and introduced 0. This exploratory replay measures search behavior. It cannot establish a change in playing strength. [Positions and paired counts](dev-pilot-post-A-02/search.md).

The earlier post-trained player lost all 8 searched games against a uniform random bot. Qwen passed on 201/270 turns with a choice (74.4%). The bot passed on 8/273 (2.9%). On Qwen’s exact positions, one independent uniform choice per turn would give 6.36 expected passes. Qwen was behind on the current area count for 173 passes. On 114 it could have captured a stone. Those counts can overlap. [Recorded choices](uniform-opponent/experiment.md) · [Test of the search rule](../reviews/50-uniform.md)

Among the pilot's training positions with a legal placement, White passed on 104/1,518 turns in the first block and 920/1,476 in the last. Even in White victories in the last block, 145/247 selected White turns were passes. Search assigned pass 59.0% of visits on those turns. A win label alone would retain many passes. [Training targets](dev-pilot-post-A-02/training-passes.md).

The search estimate includes the root prediction once. Averaging squared error within games, then across games, it fit self-play outcomes better than the network alone in 16 of 16 blocks over full games and 10 of 16 in the opening. A second pass would have won immediately in 1,160 positions. Search visited pass in 652 and the player chose it in 638. Taking the first winning second pass for either side would have changed 69 of 1,728 results. The player with that opportunity later drew 36 games and lost 33. This replay measures decisions in the recorded games. Playing strength requires separate matches. [Outcome and pass analysis](dev-pilot-post-A-02/values.md).

Across the post-trained pilot blocks, 675 of 765 drawn games ended without a stone removed or a point of empty territory awarded. The separate prediction for blocks 8–16 is **supported** (519 qualifying draws among 527 observed in that window). [What determined the tied scores](../reviews/14-drawn-games.md).

In the first 4 pilot blocks, 16,746 of 50,956 repeat predictions differed from the first reading of the same prompt under fixed weights. In 119 cases the top moves did not overlap after applying the later legal mask to both. Comparing each prompt with its first reading at the same batch size gave 0 differences in 31,458 repeats. These are network scores inside search. The actual player samples from visit counts. [Batch size and legal moves](../reviews/13-batch-timing.md).

A checkpoint write failed in block 2 of dev-pilot-post-A-02. We repeated 48 updates on the same positions in the same order. The highest-scoring legal move differed on 96 of 3,072 positions (3.125%). Only the resumed updates feed the next player. This measures sensitivity during training. [Restart analysis and time cost](../reviews/08-recovery.md).

The initial post-trained player met the fixed-batch criteria after 128 updates on 4 positions. The largest policy KL was 5.801e-05 nats and the largest absolute outcome error was 0.0003008. These positions were used for training. The test measures memorization. [Fixed-batch diagnostic](fixed-batch/experiment.md).

[Checkpoint matches by opening, color and mode](head-to-head/experiment.md) · [Interpretation](head-to-head/learnings.md).

- [dev-timing9-post-A-01](dev-timing9-post-A-01/learnings.md) · timing
- [dev-pilot-post-A-02](dev-pilot-post-A-02/learnings.md) · development
- [dev-control-base-A-03](dev-control-base-A-03/learnings.md) · development
<!-- end runs -->
