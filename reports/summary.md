# Study summary

**0/180 study runs evaluated** · 0/60 initial · 0/120 deferred · 0 study models trained · 180 evaluations outstanding · 0 development runs trained.

The first model-free test suite passed 63 checks. The example game uses a scripted player. Qwen has no measured score yet.

**Last operational snapshot** · 2026-12-26 22:30:14 UTC · dev-timing9-post-A-01 · 9×9 timing with 16-simulation search, 0/3 blocks saved, 13 optimizer updates · in progress.

Post-trained Qwen starts with search-guided reinforcement learning. A rule engine supplies legal moves. Training fits the search visits and signed final outcomes. We evaluate with search first, then test direct play. Base starts independently. [Methods](standardized-methods-review.md) · [Order](amendments.md) · [Evidence](../results/study.json) · [Scripted check](../results/rehearsal.json)

| Run | Type | Board | Games | Updates | Minutes | Search | Direct |
|---|---|---:|---:|---:|---:|---|---|
| Post-trained A | First timing run | 9×9 | Pending | Pending | Pending | Pending | Pending |

No complete timing estimate yet. The pilot target is 12 hours. The one-week study target may extend. Check the first update, each group and the export before starting the pilot.

## Matched model comparisons

Mean changes are percentage points on the fixed tactical and classical MCTS panel. Each row aggregates only evaluated study seeds. [Protocol](preregistration.md) · [Raw records](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay)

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
