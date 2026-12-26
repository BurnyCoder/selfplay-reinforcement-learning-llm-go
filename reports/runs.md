# Run matrix

[Machine-readable assignments](../protocol/jobs.csv) · [Design](../protocol/study.toml) · [Execution rules](preregistration.md) · [Progress](progress.md)

## Latest verified results

<!-- begin status -->
**0/180 study runs evaluated** · 0/60 initial · 0/120 deferred · 0 study models trained · 180 evaluations outstanding · 0 development runs trained.

The first model-free test suite passed 63 checks. The example game uses a scripted player. Qwen has no measured score yet.

**Last operational snapshot** · 2026-12-26 22:48:04 UTC · dev-timing9-post-A-01 · 9×9 timing with 16-simulation search, 2/3 blocks saved, 57 optimizer updates · in progress.

| Run | Type | Board | Games | Updates | Minutes | Search | Direct |
|---|---|---:|---:|---:|---:|---|---|
| Post-trained A | First timing run | 9×9 | Pending | Pending | Pending | Pending | Pending |

No complete timing estimate yet. The pilot target is 12 hours. The one-week study target may extend. Check the first update, each group and the export before starting the pilot.
<!-- end status -->

## Work in order

**Train with search first.** Start on 9×9 with post-trained Qwen3.5-0.8B in A. Both colors use [AlphaZero-style MCTS](standardized-methods-review.md#what-the-two-searches-teach-qwen) with 16 simulations per move. The reinforcement learning update fits the visit distribution and a win, draw or loss reward of +1, 0 or −1 for the side to play. The updated LoRA adapters and policy and value heads generate the next self-play block. Apply the 7×7 fallback only by the registered timing rule. Evaluate with search first, then without it. Repeat from the original Base checkpoint on the same board. See [the dated order](amendments.md).

Every assignment has a configuration, seed, starting weights, source for its first training block, move output, trainable weights, search and matching assessment counts. The CSV is prospective. Its first row is the post-trained checkpoint. Score availability must come from verified game records, independent of the order here.

| Stage | Seeds | Pure | Relabeling | Imitation | New runs | Evaluation games before reuse | Complete at registration |
|---|---|---:|---:|---:|---:|---:|---:|
| Initial comparison | 1–3 | 36 | 12 | 12 | 60 | 193,536 | 0 |
| Deferred comparison | 4–8 | 60 | 20 | 20 | 100 | 322,560 | 0 |
| Final paired A | 9–18 | 20 | 0 | 0 | 20 | 66,560 | 0 |

## Configuration differences

The full [condition table](preregistration.md#units-pairing-and-schedule) specifies every model, output, search and training source. Post and Base each contribute 82 runs. The shared random controls contribute 16 more. A–F update adapters and the relevant new heads. H freezes the text model. X updates all text weights. G changes the complete training search algorithm. Keep starting states, including randomly initialized heads, for paired matches.

Each run has two endpoint assessments with direct and searched play. Each mode has six opponent settings, 64 openings and two colors. A–F add one direct assessment after the first block against two settings. Thus 116 pure runs and 116 interim assessments are different sets whose intersection is 52 runs. The full schedule contains 582,656 games, excluding pilots and any reruns. Preserving identical cached matches could reduce executed work. Both counts must be reported.

## Pilot, cost and timing

No speed measurements exist at registration. Use post-trained A for timing before checking Base. The isolated pilot targets 12 hours with no effect on the study denominator. A training block targets half an hour of the slowest observed training throughput. If each study run then took eight hours, the training component alone would require 1,440 hours on one device. This is conditional arithmetic. Actual rates, terminal evaluations, expert generation, publication time and interruptions will determine duration. The user authorized extending the one-week target to keep all comparisons.

The available local RTX 5070 Laptop GPU has 8,151 MiB of dedicated memory. The host reports eight physical CPU cores, 16 logical processors and about 31 GiB of visible RAM. Record measured utilization, peaks and elapsed time by phase. No cloud instance is reserved. Local electricity cost requires a measured energy estimate and tariff. No unmeasured cost is reported as zero.
