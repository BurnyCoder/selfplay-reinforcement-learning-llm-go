# Run matrix

[Machine-readable assignments](../protocol/jobs.csv) · [Design](../protocol/study.toml) · [Execution rules](preregistration.md) · [Progress](progress.md)

## Latest verified results

<!-- begin status -->
**0/180 study runs evaluated** · 0/60 initial · 0/120 deferred · 0 study models trained · 180 evaluations outstanding · 2 development runs trained.

Latest record **dev-pilot-post-A-02**. It completed 1,728 games and 768 optimizer updates in 334.4 minutes of recorded block time. Primary pair with search 0.00% → 0.00% (+0.00 pp). Direct play 0.00% → 0.00% (+0.00 pp). Both players lost every game against the tactical bot and classical search in both modes. These results cannot rank the two checkpoints. This is development evidence only.

**Post-trained pilot against its own starting weights** · With search the trained player scored 0/32 points (0.00%, wins / draws / losses = 0 / 0 / 32). Without search the trained player scored 1.5/32 points (4.69%, wins / draws / losses = 1 / 1 / 30). The initial checkpoint scored higher in both modes. This comparison uses one development seed.

**Time estimate** · Conditional training projection is 5.57 h per model and 1,003.3 h for untrained assignments using the mean recorded time per complete training run. This excludes evaluations, teacher generation, uploads and interruptions. Other architectures can have different costs. Check each block and after interruptions. In dev-pilot-post-A-02, searched matches took 53.8 min and direct matches 3.2 min. Scaling from 8 to 16 games per batch for 582,656 outstanding study games gives 1,377 h of matches at fixed time per batch or 2,754 h at fixed time per game. Including training gives 99.2 or 156.6 continuous days, respectively. Neither scenario is a bound.

| Run | Type | Board | Games | Updates | Minutes | Search | Direct |
|---|---|---:|---:|---:|---:|---|---|
| dev-timing9-post-A-01 | timing | 9×9 | 48 | 82 | 43.7 | Timing only | Timing only |
| dev-pilot-post-A-02 | development | 9×9 | 1,728 | 768 | 334.4 | 0.00% → 0.00% (+0.00 pp) | 0.00% → 0.00% (+0.00 pp) |

Taking the first winning second pass for Qwen would have changed 6 of 192 pilot matches and added 6 points across the scheduled games. This hypothetical total combines both checkpoints and modes. Official scores use the original moves. [Analysis protocol](reviews/10-development-values.md).

In the last block of dev-timing9-post-A-01, 160/160 opening decisions with alternatives put all 16 visits on the first move explored. The second traversal repeated that move 160/160 times with the recorded value term and 19/160 times with that term set to zero. Removing it prevented 141 repeats and introduced 0. This exploratory replay measures search behavior. It cannot establish a change in playing strength. [Positions and paired counts](experiments/dev-timing9-post-A-01/search.md).

In the last block of dev-pilot-post-A-02, 1,065/1,440 opening decisions with alternatives put all 16 visits on the first move explored. The second traversal repeated that move 1,439/1,440 times with the recorded value term and 1,435/1,440 times with that term set to zero. Removing it prevented 4 repeats and introduced 0. This exploratory replay measures search behavior. It cannot establish a change in playing strength. [Positions and paired counts](experiments/dev-pilot-post-A-02/search.md).

Search predicted self-play outcomes with lower mean squared error than the network alone in 16 of 16 blocks over full games and 10 of 16 in the opening. A second pass would have won immediately in 1,160 positions. Search visited pass in 652 and the player chose it in 638. Taking the first winning second pass for either side would have changed 69 of 1,728 results. The player with that opportunity later drew 36 games and lost 33. This replay measures decisions in the recorded games. Playing strength requires separate matches. [Outcome and pass analysis](experiments/dev-pilot-post-A-02/values.md).

Across all reported blocks, 675 of 765 drawn games ended without a stone removed or a point of empty territory awarded. The separate prediction for blocks 8–16 is **supported** (519 qualifying draws among 527 observed in that window). [What determined the tied scores](reviews/14-drawn-games.md).

In the first 4 pilot blocks, 16,746 of 50,956 repeat predictions differed from the first reading of the same prompt under fixed weights. In 119 cases the two readings shared no highest-scoring legal move. Comparing each prompt with its first reading at the same batch size gave 0 differences in 31,458 repeats. These are network scores inside search. The actual player samples from visit counts. [Batch size and legal moves](reviews/13-batch-timing.md).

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
| dev-control-base-A-03 | LoRA, Go heads | 1 | 3,072 | 48 | 192 | Planned |
| dev-control-post-H-03 | Frozen text model, Go heads | 1 | 128 | 2 | 192 | Planned |
| dev-control-post-B-03 | LoRA, move tokens and value head | 1 | 128 | 2 | 192 | Planned |
| dev-control-post-X-03 | Full text model, Go heads | 1 | 128 | 2 | 192 | Planned |

Every training decision uses standard search. Each evaluation checks the start and finish with search first, then directly, on disjoint development openings against all settings. See the [protocol](preregistration.md#pilot-and-final-lock), [source](../src/go_study/study_lock.py) and [lock procedure](../docs/reproduce.md#study-lock). No row counts toward the study.

## Inference execution check

[Prospective rule](amendments.md) · [Measurements](../results/runtime.json) · [Implementation](../src/go_study/throughput.py)

CUDA graph replay disabled. The comparison stopped with `ValueError`. There is no valid speed estimate. The pilot uses ordinary execution.
<!-- end status -->

## Work in order

The [fixed-batch optimization check](reviews/07-fixed-batch.md) follows the first pilot's evaluation and publication. It reuses that player's original initialization and a balanced sample of its initial self-play labels. It does not collect another game, enter the registered panel, or initialize any comparison. The [full procedure](../docs/audit.md#fixed-batch-diagnostic) separates this check from the Base and control players.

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
