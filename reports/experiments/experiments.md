# Experiment index

**2026-12-27 · All runs postponed. The primary Qwen player completed 31/32 self-play games and 4 AdamW updates to its LoRA parameters. The remaining game is saved through move 84. No head-to-head games have been played with this player. Nothing is scheduled to restart.** [Saved state](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/results/checks/language-postponed.json) · [What remains](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/reviews/59-postponement.md)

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

A game is a full alternating trajectory through two passes. An update fits one effective batch of positions. Points measure wins plus half the draws. A percentage point (pp) is the difference of two scores measured in percent. Search shows how the model plays with a lookahead budget. Direct play tests the learned policy alone. There is no unique ground-truth move. See the [glossary](../../docs/glossary.md), [training schedule](../runs.md), [thresholds](../preregistration.md) and [lessons](learnings.md).

| Run | Type | Board | Games | Updates | Minutes | Search | Direct |
|---|---|---:|---:|---:|---:|---|---|
| [dev-timing9-post-A-01](dev-timing9-post-A-01/experiment.md) | timing | 9×9 | 48 | 82 | 43.7 | Timing only | Timing only |
| [dev-pilot-post-A-02](dev-pilot-post-A-02/experiment.md) | development | 9×9 | 1,728 | 768 | 334.4 | 0.00% → 0.00% (+0.00 pp) | 0.00% → 0.00% (+0.00 pp) |
| [dev-control-base-A-03](dev-control-base-A-03/experiment.md) | development | 9×9 | 32 | 48 | 62.1 | Pending | Pending |

[Primary language experiment](dev-language-post-L-plain-02/experiment.md) · [Lessons](dev-language-post-L-plain-02/learnings.md)

[Learning from pass outcomes](dev-language-post-S-terminal-02/experiment.md) · [Lessons](dev-language-post-S-terminal-02/learnings.md)

[Written move scores and value](dev-language-post-N-digits-02/experiment.md) · [Lessons](dev-language-post-N-digits-02/learnings.md)

[Sampling failure](dev-language-post-L-sample-02/experiment.md) · [Lessons](dev-language-post-L-sample-02/learnings.md)

[Greedy decoding](dev-language-post-L-eos-02/experiment.md) · [Lessons](dev-language-post-L-eos-02/learnings.md)

[Interrupted experiment](dev-language-post-L-02/experiment.md) · [Lessons](dev-language-post-L-02/learnings.md)

[Decoder timing](decode-check/experiment.md) · [Lessons](decode-check/learnings.md)

[Isolated decoder timing](decode-check-compact/experiment.md) · [Lessons](decode-check-compact/learnings.md)

[Decoder projections](partition-check/experiment.md) · [Lessons](partition-check/learnings.md)

[First scheduling check](flow-check/experiment.md) · [Lessons](flow-check/learnings.md)

[Scheduling experiment](flow-check-retest/experiment.md) · [Lessons](flow-check-retest/learnings.md)

[Chat recommendations and legality checks](dev-language-probe-post-A-02/experiment.md).

[Two self-play decisions and their exact alternatives](dev-pilot-post-A-02/decisions.md).

[Against a random bot](uniform-opponent/experiment.md) · [Lessons](uniform-opponent/learnings.md)

The initial post-trained player met the fixed-batch criteria after 128 updates on 4 positions. The largest policy KL was 5.801e-05 nats and the largest absolute outcome error was 0.0003008. These positions were used for training. The test measures memorization. [Positions and learning notes](fixed-batch/experiment.md).

[Pilot against its initial checkpoint](head-to-head/experiment.md).

[Base, first block against its own start](dev-match-base/experiment.md).

## Model families and completion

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

The initial protocol schedules 582,656 study games before reuse. Model-free tests or pilot matches never fill these rows. [Data record](../../results/study.json)
