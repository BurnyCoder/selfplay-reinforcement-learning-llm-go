# Run matrix

<!-- begin hold -->
**2026-12-27 · All runs postponed. The primary Qwen player completed 31/32 self-play games and 4 AdamW updates to its LoRA parameters. The remaining game is saved through move 84. No head-to-head games have been played with this player. Nothing is scheduled to restart.** [Saved state](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/results/checks/language-postponed.json) · [What remains](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/reviews/59-postponement.md)
<!-- end hold -->

[Machine-readable assignments](../protocol/jobs.csv) · [Design](../protocol/study.toml) · [Execution rules](preregistration.md) · [Progress](progress.md)

**Primary experiment · 27 December.** [One reason and one move](#one-reason-and-one-move) comes first after the Base match. The original, score-only pilot and the original registered study keep their own outcomes and denominators. [Change history](amendments.md).

## Head-to-head priority

The following schedule covers the earlier, numerical players. [The primary language player](#one-reason-and-one-move) runs before the outstanding rows.

**Can self-play reinforcement learning with MCTS make Qwen beat its own pre-RL checkpoint at Go?** The opponent starts with exactly the same released text weights, Go heads and adapters as its paired candidate before its first update. Use equal search on both sides, then repeat without search. Swap colors and keep draws. The [prospective follow-up rule](reviews/17-recovery-matches.md) requires a majority of outright wins with search, followed by another majority on reserved development openings. Show match points alongside wins. Never count an inference-only advantage as an improvement learned through training.

| Order | Trained player | Opponent | What the comparison tests |
|---|---|---|---|
| Original | Post-trained pilot, final | Its own initial export | [Completed loss with search](experiments/head-to-head/experiment.md). Retain this separate opening set. |
| First follow-up | Base, first complete block | Initial Base | Can the other language checkpoint learn an advantage from its first block of self-play? |
| Second follow-up | Post-trained pilot, first block | Initial post-trained player | Did its early training help? |
| Third follow-up | Post-trained pilot, final | Same initial post-trained player | Did continued training change the early advantage or deficit on the same new openings? |
| Conditional | First trained player to win a searched majority | Its own initial export | Does the win repeat on unseen openings? |
| If none qualifies | Post-trained G, then Base G if needed | Same pre-RL export as the corresponding A comparison | Can [Gumbel AlphaZero training](reviews/21-chess-transfer.md) improve play with the same ordinary PUCT evaluation for both networks? |
| Development follow-up | Separate self-play training changes if needed | Matching pre-RL export | Can changes to training address [passing and concentrated search](experiments/head-to-head/experiment.md#passes-after-the-opening) without weakening the opponent? |

Each pair plays the [declared schedule](reviews/17-recovery-matches.md) in both modes. [Opening sensitivity](reviews/20-opening-sensitivity.md) keeps both colors together and has no role in the decision. The development matrix below counts only the matches against external opponents. The additional checkpoint games have their own [runner](../src/go_study/challenges.py), [replay command](../docs/audit.md#follow-up-games), [tests](../results/checks/challenge-tests.json) and [review](reviews/18-checkpoint-comparison.md).

These follow-ups take priority over the remaining fixed-opponent checks. The [original opponent panel](preregistration.md#question-and-prediction) remains a separate test of transfer to direct play. Its registered seeds and analysis stay intact. The [amendment log](amendments.md) records which outcomes were already known.

## One reason and one move

The [language probe](reviews/27-language-probe.md) compares the starting, first-block and final post-trained adapters without updating them. It reuses selected boards from the ordinary pilot. The original software produced coordinates from numerical scores. A separate prompt now asks for one recommendation with an English reason. Record even illegal and malformed responses. The probe never changes a match score.

**Primary project experiment.** Use [post-trained Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) as the policy and value network. At every new nonterminal position it generates an English explanation until the model ends its message. Neither interface has a length cutoff. Its next-token probabilities give the legal policy and expected outcome. Standard AlphaZero-style search chooses one move. Learn with LoRA from actual visits and signed game outcomes. No new Go heads or shaping rewards. [Detailed protocol](language-protocol.md) · [Configuration](../protocol/language.toml) · [Change record](amendments.md).

| Order | Player and data | Budget and comparison |
|---|---|---|
| Stopped | [Original language run](experiments/dev-language-post-L-02/experiment.md) | Paused before any optimizer step. Exclude all game prefixes. |
| Stopped | [Greedy with no limit](experiments/dev-language-post-L-eos-02/experiment.md) | Repetition during the first search. Preserve complete answers and unfinished branches. No moves or optimizer updates. |
| Stopped | [Sampling with a diagram](experiments/dev-language-post-L-sample-02/experiment.md) | Device memory exhausted during the opening search. No moves or optimizer updates. |
| First | `dev-language-post-L-plain-02`, [explicit stone lists](reviews/36-board-prompt.md) and post-trained Qwen using [the recommended sampling settings](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/README.md) with fresh LoRA, own 9×9 games only | Two blocks, 16 search traversals every turn. Reuse updated weights in block two. |
| Second | Final language player vs its identical starting interface | Equal 16-traversal search, 32 games. A majority triggers 32 more on reserved openings. |
| Third | Both language exports separately vs uniform legal play | 16 games per export, paired by opening and color. |
| Diagnostic | Change the reason at the same board and weights | Check whether policy and value change. No match-strength claim. |
| Conditional training | [`dev-language-post-S-terminal-02`](terminal-protocol.md) · Only if the first player fails either majority. Reuse its exact first self-play block at identical initial weights. Prune proven losses from policy targets, favor verified endings early and play the second block afresh. | Same reinforcement learning, AdamW, English explanations, terminal rewards and 16 simulations. Use unmodified search on both sides and new opening families for all matches. |
| Second interface | `dev-language-post-N-digits-02` · Fresh post-trained Qwen with the same initial LoRA, natural English ending and search. Predict each preference and the outcome as a digit from 0 to 8 | Same blocks and AdamW. Play its own starting weights under equal MCTS, then play the uniform bot, on separate opening families. [Preregistration](numeric-protocol.md) · [Settings](../protocol/numbers.toml). |
| Later | Additional seeds and a matched no-reason ablation, Base comparison, outstanding earlier tests | Keep all comparisons separate from the [original matrix](../protocol/jobs.csv). |

[Search, inference and training](reviews/30-alphazero.md) follow the AlphaZero equations and sampling schedule. Train on complete positions from the cumulative replay buffer with [AdamW](language-protocol.md#training-and-evaluation-commitments) on LoRA. Search adds root noise only during self-play. Draw from visits for the first 30 plies of self-play. All subsequent actions and every match action maximize visits. [Commands and restart procedure](../docs/reproduce.md#primary-language-player).

The first run uses the local GPU. There is no cloud rental. Measure time, energy, utilization and memory for this architecture directly. Prior estimates for numerical players omit the cost of generating text. Check the [live dashboard](../docs/reproduce.md) during training and verify the completed exports before evaluation.

## Latest verified results

<!-- begin status -->
The first block supplied 256 training examples. In the second block, 15/16 games ended and supplied 512 positions with known outcomes. Across both blocks the checkpoint covers 880 moves and 14,080 MCTS simulations. Moves 85 and 86 appear only in the log. They are excluded. The second block has no optimizer updates yet.

The last process recorded peaks of 100% GPU, 6,571.7 MiB VRAM, 100% CPU and 31.25 GiB system RAM. Its own peak resident memory was 2.24 GiB. System readings include other applications.

No completion date is set. The durations below are conditional estimates for the original study schedule. They exclude the language experiments.

**Primary experiment** · The prompt requests an English explanation. After the response, Qwen’s own vocabulary gives a legal policy and a value for the mover. MCTS selects one move. AdamW updates only LoRA from root visits and game outcomes. First use the probabilities of Qwen tokens, then test written scores and a value in tokens. If the probability player fails either majority, first try [learning from proven pass outcomes](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/terminal-protocol.md). Can it beat uniform random play before Go training? Can reinforcement learning make it beat its own starting checkpoint with equal search on both sides? Test both colors and repeat the first searched majority on new openings. [Language experiment](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/runs.md#one-reason-and-one-move) · [Head-to-head schedule](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/runs.md#head-to-head-priority) · [Verify a released player](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/docs/audit.md#primary-language-player)

**Primary language experiment · 2026-12-27 22:17:04 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates · postponed. At the 22:15:42 UTC save for this block, 15/16 games had ended, with 596 moves and 9,536 simulations across all started games. After Windows restarted, the second block resumed with all 4 updates and 492 saved moves intact. Of 12 decisions replayed after that save, 11 had identical histories. The generated text changed on 0 of those positions, visits changed on 3 and the played move changed on 1. Only the resumed games supply targets. A later worker resumed from 528 saved moves, with 4 updates intact. On 21 identical histories, 0 answers, 5 visit distributions and 0 played moves changed. Across 6 recorded training intervals through 2026-12-27 22:17:04 UTC, the meter covered 5.87 hours. Estimated whole-GPU energy was 325.43 Wh and sampled peak VRAM was 8,063 MiB. These readings include other GPU use and exclude CPU power and gaps between processes.** [Evidence](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-L-plain-02/experiment.md)

**Postponed. Conditional training on proven pass outcomes · starts only after a failed searched majority against the starting Qwen in either primary panel. CPU check on the primary player’s first 284 positions. 124 policy targets would change. At 95 positions, search tried a pass that would allow the opponent to win by passing. At 29 others a second pass would lose, and at 12 it would win. The two checks agreed on all 256 sampled positions, including repeats. This check made no network updates and measured no wins.** [Pass outcomes](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-S-terminal-02/experiment.md)

**Postponed. Numeric experiment · training and matched results pending.** [Written scores](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-N-digits-02/experiment.md)

| Training condition | Updates | Vs start, search | Vs start, direct | Start vs bot | Trained vs bot |
|---|---:|---:|---:|---:|---:|
| [English, token probabilities](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-L-plain-02/experiment.md) | 4 so far | Pending | — | Pending | Pending |
| [English, proven pass targets](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-S-terminal-02/experiment.md) | Pending | Pending | — | Pending | Pending |
| [English, written scores](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-N-digits-02/experiment.md) | Pending | Pending | — | Pending | Pending |
| [Post-trained, Go heads](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/head-to-head/experiment.md) | 768 | 0/0/32 | 1/1/30 | 1/0/7 | 0/0/8 |
| [Base, first block](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-match-base/experiment.md) | 48 | 11/0/21 | 1/0/31 | — | — |

Each cell shows wins / draws / losses for the named player. “Start” means the same model before Go reinforcement learning. Each checkpoint pair swaps colors with equal search budgets. Direct play disables search on both sides. The bot chooses uniformly among legal moves including pass. Only Qwen searches in the bot columns. Training volumes and openings differ between rows. A dash means no separate score in this row.

**Latest head-to-head** · Base, first block against its own start. Wins/draws/losses with search 11/0/21 (34.38% of points), without search 1/0/31 (3.12%). No searched majority for a trained player in the completed follow-ups.

**Post-trained pilot** · With search on both sides, trained Qwen lost all 32 games to its starting checkpoint. Without search the trained player scored 1.5/32 points (4.69%, wins / draws / losses = 1 / 1 / 30). The initial checkpoint scored higher in both modes. This comparison uses one development seed.

**Did it beat random play?** Against a bot that picks uniformly from legal moves, Qwen won 1/8 before Go training and 0/8 afterward with search. Without search it won 0/8 before and 1/8 afterward. In the separate head-to-head games with search, White passed on 18/271 turns before training and 245/316 afterward. Frequent passing is a clue. These games alone cannot establish why the trained player lost. [Random opponent](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-pilot-post-A-02/experiment.md) · [Pass counts](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/head-to-head/experiment.md#passes-after-the-opening)

**0/180 study runs evaluated** · 0/60 initial · 0/120 deferred · 0 study models trained · 180 evaluations outstanding · 3 development runs trained.

Latest numerical run **dev-control-base-A-03**. It completed 32 games and 48 optimizer updates in 62.1 minutes of recorded block time. Scores against the fixed opponents are pending. This is development evidence only.

**Last operational snapshot** · 2026-12-27 22:17:04 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates, 256 examples used by AdamW, minimum 256 per block · postponed. At 29.3 min in this process, GPU 68%, VRAM 4378.6 MiB, CPU 42.9%, system RAM 19.332 GiB. At the 22:15:42 UTC save for this block, 15/16 games had ended, with 596 moves and 9,536 simulations across all started games. Completed games supplied 512 signed training targets. Each batch must finish before updates, even after reaching the position minimum.

**Time estimate** · Conditional training projection is 5.57 h per model and 1,003.3 h for untrained assignments using the mean recorded time per complete training run. This excludes evaluations, teacher generation, uploads and interruptions. Other architectures can have different costs. Check each block and after interruptions. In dev-pilot-post-A-02, searched matches took 53.8 min and direct matches 3.2 min. Scaling from 8 to 16 games per batch for 582,656 outstanding study games gives 1,377 h of matches at fixed time per batch or 2,754 h at fixed time per game. Including training gives 99.2 or 156.6 continuous days, respectively. Neither scenario is a bound.

[Independent scientific review](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/reviews/independent-audit.md) · The numerical comparisons measure single development runs. The registered cross-seed test and the language player's match screen have separate decision rules. [Recount and limitations](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/reviews/evidence-audit.md) · **Unverified** in this audit are the historical CPU prediction differences. The saved comparison lacks the full CPU vectors. No conclusion relies on those differences.

| Run | Type | Board | Games | Updates | Minutes | Search | Direct |
|---|---|---:|---:|---:|---:|---|---|
| dev-timing9-post-A-01 | timing | 9×9 | 48 | 82 | 43.7 | Timing only | Timing only |
| dev-pilot-post-A-02 | development | 9×9 | 1,728 | 768 | 334.4 | 0.00% → 0.00% (+0.00 pp) | 0.00% → 0.00% (+0.00 pp) |
| dev-control-base-A-03 | development | 9×9 | 32 | 48 | 62.1 | Pending | Pending |

### Follow-up results against the starting weights

Wins, draws and losses refer to the trained player. A draw earns half a point. Each new pair uses both colors on the same board. Only a repeat uses the reserved openings.

| Trained checkpoint | Updates | Searched W/D/L | Points | Direct W/D/L | Points |
|---|---:|---:|---:|---:|---:|
| [Base, first block](experiments/dev-match-base/experiment.md) | 48 | 11/0/21 | 11/32 | 1/0/31 | 1/32 |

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

5/9 answers gave one legal move in the required format. 0/9 matched the move played. 2/9 reached the token limit. These selected examples measure neither playing strength nor the accuracy of the prose. [Language probe](experiments/dev-language-probe-post-A-02/experiment.md).

[How Qwen chose a move](experiments/dev-pilot-post-A-02/decisions.md) · A winning pass and a missed win with the same trained weights.

Taking the first winning second pass for Qwen would have changed 6 of 192 pilot matches and added 6 points across the scheduled games. This hypothetical total combines both checkpoints and modes. Official scores use the original moves. [Analysis protocol](reviews/10-development-values.md).

In the last block of dev-timing9-post-A-01, 160/160 opening decisions with alternatives put all 16 visits on the first move explored. The second traversal repeated that move 160/160 times with the recorded value term and 19/160 times with that term set to zero. Removing it prevented 141 repeats and introduced 0. This exploratory replay measures search behavior. It cannot establish a change in playing strength. [Positions and paired counts](experiments/dev-timing9-post-A-01/search.md).

In the last block of dev-pilot-post-A-02, 1,065/1,440 opening decisions with alternatives put all 16 visits on the first move explored. The second traversal repeated that move 1,439/1,440 times with the recorded value term and 1,435/1,440 times with that term set to zero. Removing it prevented 4 repeats and introduced 0. This exploratory replay measures search behavior. It cannot establish a change in playing strength. [Positions and paired counts](experiments/dev-pilot-post-A-02/search.md).

The earlier post-trained player lost all 8 searched games against a uniform random bot. Qwen passed on 201/270 turns with a choice (74.4%). The bot passed on 8/273 (2.9%). On Qwen’s exact positions, one independent uniform choice per turn would give 6.36 expected passes. Qwen was behind on the current area count for 173 passes. On 114 it could have captured a stone. Those counts can overlap. [Recorded choices](experiments/uniform-opponent/experiment.md) · [Test of the search rule](reviews/50-uniform.md)

Among the pilot's training positions with a legal placement, White passed on 104/1,518 turns in the first block and 920/1,476 in the last. Even in White victories in the last block, 145/247 selected White turns were passes. Search assigned pass 59.0% of visits on those turns. A win label alone would retain many passes. [Training targets](experiments/dev-pilot-post-A-02/training-passes.md).

The search estimate includes the root prediction once. Averaging squared error within games, then across games, it fit self-play outcomes better than the network alone in 16 of 16 blocks over full games and 10 of 16 in the opening. A second pass would have won immediately in 1,160 positions. Search visited pass in 652 and the player chose it in 638. Taking the first winning second pass for either side would have changed 69 of 1,728 results. The player with that opportunity later drew 36 games and lost 33. This replay measures decisions in the recorded games. Playing strength requires separate matches. [Outcome and pass analysis](experiments/dev-pilot-post-A-02/values.md).

Across the post-trained pilot blocks, 675 of 765 drawn games ended without a stone removed or a point of empty territory awarded. The separate prediction for blocks 8–16 is **supported** (519 qualifying draws among 527 observed in that window). [What determined the tied scores](reviews/14-drawn-games.md).

In the first 4 pilot blocks, 16,746 of 50,956 repeat predictions differed from the first reading of the same prompt under fixed weights. In 119 cases the top moves did not overlap after applying the later legal mask to both. Comparing each prompt with its first reading at the same batch size gave 0 differences in 31,458 repeats. These are network scores inside search. The actual player samples from visit counts. [Batch size and legal moves](reviews/13-batch-timing.md).

A checkpoint write failed in block 2 of dev-pilot-post-A-02. We repeated 48 updates on the same positions in the same order. The highest-scoring legal move differed on 96 of 3,072 positions (3.125%). Only the resumed updates feed the next player. This measures sensitivity during training. [Restart analysis and time cost](reviews/08-recovery.md).

The initial post-trained player met the fixed-batch criteria after 128 updates on 4 positions. The largest policy KL was 5.801e-05 nats and the largest absolute outcome error was 0.0003008. These positions were used for training. The test measures memorization. [Fixed-batch diagnostic](experiments/fixed-batch/experiment.md).

[Checkpoint matches by opening, color and mode](experiments/head-to-head/experiment.md) · [Interpretation](experiments/head-to-head/learnings.md).

## Board and training volume

| Board | Group | Selected | Seconds | Selected per second |
|---|---:|---:|---:|---:|
| [9×9](../results/runs/dev-timing9-post-A-01.json) | 1 | 2,112 | 960.030 | 2.1999 |
| [9×9](../results/runs/dev-timing9-post-A-01.json) | 2 | 1,536 | 890.938 | 1.7240 |
| [9×9](../results/runs/dev-timing9-post-A-01.json) | 3 | 1,600 | 773.187 | 2.0694 |

On 9×9 the slowest group took 960.030 seconds. Repeating it 16 times gives 4.27 hours for the board decision. The registered limit is 8 hours.

The [timing rule](preregistration.md#pilot-and-final-lock) selected **9×9**. Multiplying the slowest unrounded rate (displayed as 1.7240 selected positions per second) by 1,800 seconds and rounding down to batches of 64 with a one-batch minimum gives **3,072 positions per block**. Each full run has 49,152 examples over 768 updates. Duration estimates must also include any extra groups needed to fill a block.

## Development before the study lock

Each row restarts Qwen. The numbers are planned budgets. The pilot measures the full loop. Base checks the full block volume. The shorter controls check the other trainable components and GPU memory. Their unequal budgets preclude a comparison of playing strength.

| Development ID | Weights and move interface | Blocks | Fitted positions | Updates | Matches | Status |
|---|---|---:|---:|---:|---:|---|
| dev-pilot-post-A-02 | LoRA, Go heads | 16 | 49,152 | 768 | 192 | [Evaluated](experiments/dev-pilot-post-A-02/experiment.md) |
| dev-control-base-A-03 | LoRA, Go heads | 1 | 3,072 | 48 | 192 | [Training complete](experiments/dev-control-base-A-03/experiment.md) |
| dev-control-post-H-03 | Frozen text model, Go heads | 1 | 128 | 2 | 192 | Planned |
| dev-control-post-B-03 | LoRA, move tokens and value head | 1 | 128 | 2 | 192 | Planned |
| dev-control-post-X-03 | Full text model, Go heads | 1 | 128 | 2 | 192 | Planned |

The preceding rows train with ordinary PUCT. Each evaluation checks the start and finish with search first, then directly, on disjoint development openings against all settings. See the [protocol](preregistration.md#pilot-and-final-lock), [source](../src/go_study/study_lock.py) and [lock procedure](../docs/reproduce.md#study-lock). No row counts toward the study.

### Conditional Gumbel training

These are separate development interventions with the same initial export as the corresponding first-block player. Both actors at evaluation use ordinary PUCT first and direct play second. The counts below exclude any repeat. [Decision rule](reviews/21-chess-transfer.md).

| Run | Fitted positions | Updates | Head-to-head games | Status |
|---|---:|---:|---:|---|
| dev-search-post-G-02 | 3,072 | 48 | 64 | Conditional |
| dev-search-base-G-03 | 3,072 | 48 | 64 | Conditional |

## Inference execution check

[Prospective rule](amendments.md) · [Measurements](../results/runtime.json) · [Implementation](../src/go_study/throughput.py)

CUDA graph replay disabled. The comparison stopped with `ValueError`. There is no valid speed estimate. The pilot uses ordinary execution.
<!-- end status -->

## Work in order

The [fixed-batch optimization check](experiments/fixed-batch/experiment.md) followed the first pilot's evaluation and publication. It reuses that player's original initialization and a balanced sample of its initial self-play labels. It does not collect another game, enter the registered panel, or initialize any comparison. The [full procedure](../docs/audit.md#fixed-batch-diagnostic) separates this check from the Base and control players.

**Train with search first.** Start on 9×9 with post-trained Qwen3.5-0.8B in A. Both colors use [AlphaZero-style MCTS](standardized-methods-review.md#what-the-two-searches-teach-qwen) with 16 simulations per move. The reinforcement learning update fits the visit distribution and a win, draw or loss reward of +1, 0 or −1 for the side to play. The updated LoRA adapters and policy and value heads generate the next self-play block. Apply the 7×7 fallback only by the registered timing rule. Evaluate with search first, then without it. Repeat from the original Base checkpoint on the same board. See [the dated order](amendments.md).

Every assignment has a configuration, seed, starting weights, source for its first training block, move output, trainable weights, search and matching assessment counts. The CSV is prospective. Its first row is the post-trained checkpoint. Score availability must come from verified game records, independent of the order here.

| Stage | Seeds | Pure | Relabeling | Imitation | New runs | Evaluation games before reuse | Complete at registration |
|---|---|---:|---:|---:|---:|---:|---:|
| Initial comparison | 1–3 | 36 | 12 | 12 | 60 | 193,536 | 0 |
| Deferred comparison | 4–8 | 60 | 20 | 20 | 100 | 322,560 | 0 |
| Final paired A | 9–18 | 20 | 0 | 0 | 20 | 66,560 | 0 |

## Configuration differences

[Paired comparisons and threshold counts](comparisons.md) distinguish improvement after training from absolute score. Comparisons of the two move interfaces use B with A, D with C and F with E. The expert comparisons also show the first block against the matching pure arm. The [pairing tests](../tests/test_contrasts.py) use constructed scores to check the arithmetic.

The full [condition table](preregistration.md#units-pairing-and-schedule) specifies every model, output, search and training source. Post and Base each contribute 82 runs. The shared random controls contribute 16 more. A–F update adapters and the relevant new heads. H freezes the text model. X updates all text weights. G changes the complete training search algorithm. Keep starting states, including randomly initialized heads, for paired matches.

Each run has two endpoint assessments with direct and searched play. Each mode has six opponent settings, 64 openings and two colors. A–F add one direct assessment after the first block against two settings. Thus 116 pure runs and 116 interim assessments are different sets whose intersection is 52 runs. The full schedule contains 582,656 games, excluding pilots and any reruns. Preserving identical cached matches could reduce executed work. Both counts must be reported.

## Pilot, cost and timing

No speed measurements exist at registration. Use post-trained A for timing before checking Base. The isolated pilot targets 12 hours with no effect on the study denominator. A training block targets half an hour of the slowest observed training throughput. If each study run then took eight hours, the training component alone would require 1,440 hours on one device. This is conditional arithmetic. Actual rates, terminal evaluations, expert generation, publication time and interruptions will determine duration. The user authorized extending the one-week target to keep all comparisons.

The available local RTX 5070 Laptop GPU has 8,151 MiB of dedicated memory. The host reports eight physical CPU cores, 16 logical processors and about 31 GiB of visible RAM. Record measured utilization, peaks and elapsed time by phase. No cloud instance is reserved. Local electricity cost requires a measured energy estimate and tariff. No unmeasured cost is reported as zero.
