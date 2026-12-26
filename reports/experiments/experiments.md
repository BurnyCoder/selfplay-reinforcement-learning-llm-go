# Experiment index

**0/180 study runs evaluated** · 0/60 initial · 0/120 deferred · 0 study models trained · 180 evaluations outstanding · 0 development runs trained.

The first model-free test suite passed 63 checks. The example game uses a scripted player. Qwen has no measured score yet.

**Last operational snapshot** · 2026-12-26 22:33:20 UTC · dev-timing9-post-A-01 · 9×9 timing with 16-simulation search, 1/3 blocks saved, 33 optimizer updates · in progress.

A game is a full alternating trajectory through two passes. An update fits one effective batch of positions. Points measure wins plus half the draws. A percentage point (pp) is the difference of two scores measured in percent. Search shows how the model plays with a lookahead budget. Direct play tests the learned policy alone. There is no unique ground-truth move. See the [glossary](../../docs/glossary.md), [training schedule](../runs.md), [thresholds](../preregistration.md) and [lessons](learnings.md).

| Run | Type | Board | Games | Updates | Minutes | Search | Direct |
|---|---|---:|---:|---:|---:|---|---|
| Post-trained A | First timing run | 9×9 | Pending | Pending | Pending | Pending | Pending |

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
