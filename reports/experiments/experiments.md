# Experiment index

**0/180 study runs evaluated** · 0/60 initial · 0/120 deferred · 0 study models trained · 180 evaluations outstanding · 1 development run trained.

Latest record **dev-timing9-post-A-01**. It completed 48 games and 82 optimizer updates in 43.7 minutes of recorded block time. The timing rule selects 9×9 and 3,072 positions per block. This measures throughput only.

**Last operational snapshot** · 2026-12-27 03:45:19 UTC · dev-pilot-post-A-02 · 9×9 training with 16-simulation search, 12/16 blocks saved, 576/768 optimizer updates, 36,864/49,152 training positions processed, 392 collected for a 3,072-position sample in this block · in progress. At 21.0 min per self-play block over 11 completed blocks, projected remaining training time was 1.37 h. Game lengths vary. Evaluation and publication take additional time.

A game is a full alternating trajectory through two passes. An update fits one effective batch of positions. Points measure wins plus half the draws. A percentage point (pp) is the difference of two scores measured in percent. Search shows how the model plays with a lookahead budget. Direct play tests the learned policy alone. There is no unique ground-truth move. See the [glossary](../../docs/glossary.md), [training schedule](../runs.md), [thresholds](../preregistration.md) and [lessons](learnings.md).

| Run | Type | Board | Games | Updates | Minutes | Search | Direct |
|---|---|---:|---:|---:|---:|---|---|
| [dev-timing9-post-A-01](dev-timing9-post-A-01/experiment.md) | timing | 9×9 | 48 | 82 | 43.7 | Timing only | Timing only |

[Development pilot in progress](dev-pilot-post-A-02/experiment.md) · [Outcome predictions and second passes](dev-pilot-post-A-02/values.md).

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
