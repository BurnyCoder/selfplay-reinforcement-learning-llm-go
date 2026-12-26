# Progress

## Latest verified status

<!-- begin status -->
**0/180 study runs evaluated** · 0/60 initial · 0/120 deferred · 0 study models trained · 180 evaluations outstanding · 0 development runs trained.

The first model-free test suite passed 63 checks. The example game uses a scripted player. Qwen has no measured score yet.

No measured speed yet. The pilot target is 12 hours. The one-week study target may extend. We will check the first run as soon as the first move and first update arrive.

Local compute only. No training charges yet.
<!-- end status -->

[Live run instructions](../docs/reproduce.md) · [Frozen evidence](../results/study.json) · [Experiment history](experiments/experiments.md)

## 26 December 2026 · Rehearsal

Completed the [independent runtime review](reviews/02-runtime.md) and [model-free checks](../results/rehearsal.json). A faulty UCT chain traversal stalled the initial test. The regression and comparison with the Python referee passed after the repair. Next is a public preflight release before the first MCTS decision by post-trained Qwen.

## 26 December 2026 · Registration

The three [reviews](literature-review.md), [plan](plan.md), [prospective protocol](preregistration.md) and [ordered assignment list](../protocol/jobs.csv) are ready. All scores are pending. No pilot, training or evaluation has run. The two original Qwen checkpoints are listed in the [public collection](https://huggingface.co/collections/BurnyCoder/learning-go-through-self-play-and-mcts-with-qwen-6b302d537f2cb348ec982765).

| Work | Complete | Remaining |
|---|---:|---:|
| Initial study runs | 0 | 60 |
| Deferred study runs | 0 | 120 |
| Training and evaluation releases | 0 | 360 |

Next comes the design audit, followed by implementation, tests and a public preflight release. Post-trained A will run first and Base A second. See [run assumptions](runs.md#pilot-cost-and-timing) for hardware and the conditional duration. Actual compute and time are unknown. No cloud charges or training resource use have been incurred. No wait is scheduled during implementation.

## 26 December 2026 · Core implementation

The [design review](reviews/01-design.md), [referee](../src/go_study/go.py), [search](../src/go_study/search.py), [Qwen wrapper](../src/go_study/model.py), [reinforcement learning loop](../src/go_study/training.py) and their test specifications are on GitHub. Validation is pending. Work continues on fixed opponents, match statistics, release tools and public reporting. Both pinned releases have been downloaded. No inference, GPU training, evaluation costs or measured rates yet. [Search will run first](amendments.md) on post-trained A. The 60 initial and 120 later assignments remain pending.
