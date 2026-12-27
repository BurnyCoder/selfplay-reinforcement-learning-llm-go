# Experiment index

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

A game is a full alternating trajectory through two passes. An update fits one effective batch of positions. Points measure wins plus half the draws. A percentage point (pp) is the difference of two scores measured in percent. Search shows how the model plays with a lookahead budget. Direct play tests the learned policy alone. There is no unique ground-truth move. See the [glossary](../../docs/glossary.md), [training schedule](../runs.md), [thresholds](../preregistration.md) and [lessons](learnings.md).

| Run | Type | Board | Games | Updates | Minutes | Search | Direct |
|---|---|---:|---:|---:|---:|---|---|
| [dev-timing9-post-A-01](dev-timing9-post-A-01/experiment.md) | timing | 9×9 | 48 | 82 | 43.7 | Timing only | Timing only |
| [dev-pilot-post-A-02](dev-pilot-post-A-02/experiment.md) | development | 9×9 | 1,728 | 768 | 334.4 | 0.00% → 0.00% (+0.00 pp) | 0.00% → 0.00% (+0.00 pp) |
| [dev-control-base-A-03](dev-control-base-A-03/experiment.md) | development | 9×9 | 32 | 48 | 62.1 | Pending | Pending |

[Primary language experiment](dev-language-post-L-plain-02/experiment.md) · [Lessons](dev-language-post-L-plain-02/learnings.md)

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
