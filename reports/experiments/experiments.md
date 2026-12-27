# Experiment index

**0/180 study runs evaluated** · 0/60 initial · 0/120 deferred · 0 study models trained · 180 evaluations outstanding · 2 development runs trained.

Latest record **dev-pilot-post-A-02**. It completed 1,728 games and 768 optimizer updates in 334.4 minutes of recorded block time. Verified match scores are pending. This is development evidence only.

**Last operational snapshot** · 2026-12-27 05:45:44 UTC · dev-pilot-post-A-02 · 9×9 PUCT evaluation, final checkpoint vs uct, 56/192 games recorded · in progress. At 38.3 min in this process, GPU 18%, VRAM 2402.2 MiB, CPU 36.7%, system RAM 20.772 GiB.

**Time estimate** · Conditional training projection is 5.57 h per model and 1,003.3 h for untrained assignments using the mean recorded time per complete training run. This excludes evaluations, teacher generation, uploads and interruptions. Other architectures can have different costs. Check each block and after interruptions.

A game is a full alternating trajectory through two passes. An update fits one effective batch of positions. Points measure wins plus half the draws. A percentage point (pp) is the difference of two scores measured in percent. Search shows how the model plays with a lookahead budget. Direct play tests the learned policy alone. There is no unique ground-truth move. See the [glossary](../../docs/glossary.md), [training schedule](../runs.md), [thresholds](../preregistration.md) and [lessons](learnings.md).

| Run | Type | Board | Games | Updates | Minutes | Search | Direct |
|---|---|---:|---:|---:|---:|---|---|
| [dev-timing9-post-A-01](dev-timing9-post-A-01/experiment.md) | timing | 9×9 | 48 | 82 | 43.7 | Timing only | Timing only |
| [dev-pilot-post-A-02](dev-pilot-post-A-02/experiment.md) | development | 9×9 | 1,728 | 768 | 334.4 | Pending | Pending |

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
