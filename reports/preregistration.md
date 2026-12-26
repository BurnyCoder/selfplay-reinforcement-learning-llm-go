# Can Qwen learn Go from its own games?

**Prospective protocol v1 · 26 December 2026.** Registered before any project model calls, pilot outcomes or study results. [Settings](../protocol/study.toml) and the [complete job register](../protocol/jobs.csv) form part of this document. The [approved plan](plan.md) gives context, and the [methods review](standardized-methods-review.md) gives the equations, implementation checks and sources. Changes require an entry in the [amendment log](amendments.md) with time, motivation, affected runs and information already visible.

## Question and prediction

Can self-play with a short Monte Carlo tree search teach a small, general language model to choose stronger legal Go moves when it can no longer search? At each decision search estimates a distribution over moves. A complete game's outcome supplies the value target. The causal intervention studied here is the training procedure as a whole under a fixed budget. Earlier Go exposure during language pretraining is unknown.

**One confirmatory hypothesis.** For a new random training seed of Base A, the probability of improving by at least five percentage points on the fixed direct-play panel exceeds one half. Estimate this probability conditional on the fixed opponents, opening histories and implementation. The order of execution is post-trained Qwen first and Base second, as requested before registration. Base A remains the single confirmatory arm. Post-trained A is the matched replication. See [the catalog comparison](state-of-the-art-review.md#the-two-qwen-releases).

**Evidence against the prediction.** Fewer than 13 of 18 complete Base A seeds meeting the criterion leaves it unconfirmed. A two-sided upper confidence endpoint below one half would weigh against it. An improvement only under search does not establish improved direct play. Failure to beat a random initialization under matched tuning weighs against a transfer advantage at this budget. A negative result is retained.

## Units, pairing and schedule

One run is a new initialization, independent actor and fixed training schedule. Model evaluations and replayed positions are dependent within a run. Use the ordered study integers in [study.toml](../protocol/study.toml), generated once with `random.Random(20261226).sample(range(10000000, 89999999), 18)`. Seed indices are one-based. Development seeds start at 91000001 and never count. Derive named random streams for the heads, backbone, adapters, game, search, training shuffle and match tie breaks. Keep the same head, adapter and random-backbone initializations for matched comparisons. Never transfer updated weights between seeds.

[The schedule generator](../protocol/register.py) fixes 20 configurations. Within each seed band, complete all pure jobs, then relabeling, then imitation. In the first band complete post-A-01 before base-A-01. Include short development controls after the first pilot. Do not start the fourth study seed until all 60 first-band jobs have been evaluated, released and reviewed. Complete the next 100 before starting the last 20. The last band adds ten matched pairs only for A. No early efficacy stop or removal for poor scores. Pilot fixes cannot use study outcomes.

| Condition | Start | Updated weights | Move scores | Search | First block | Seeds per start |
|---|---|---|---|---|---|---:|
| A | Post, Base | LoRA and heads | Linear Go head | PUCT | Own games | 18 |
| B | Post, Base | LoRA and value | Tied token rows | PUCT | Own games | 8 |
| H | Post, Base | Heads only | Linear Go head | PUCT | Own games | 8 |
| A random | Random | LoRA and heads | Linear Go head | PUCT | Own games | 8 |
| G | Post, Base | LoRA and heads | Linear Go head | Gumbel | Own games | 8 |
| X | Post, Base, random | Full text model and heads | Linear Go head | PUCT | Own games | 8 |
| C, D | Post, Base | As A, B | Head, tokens respectively | PUCT | Relabeled A, B | 8 |
| E, F | Post, Base | As A, B | Head, tokens respectively | PUCT | Imitation | 8 |

Count the two random conditions only once each when contrasting both checkpoints. Verify a fresh empty training pool at every start. Store source hashes, ordered prefixes, outcomes, target source and checkpoint version for every game. Exclude evaluation and teacher inputs from every pure run.

## Pilot and final lock

Use [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) before [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/tree/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68). Use only the text decoder. The primary analysis uses fixed jobs without any pilot weight transfer.

1. Warm up on post-trained A. Time three sequential groups of 16 complete 9×9 games with full logging and updates on separate development randomness. Synchronize at timing boundaries. Choose without examining scores. Multiply the slowest group time by 16. Keep 9×9 if this takes at most eight projected hours. Otherwise repeat on 7×7. If both exceed eight hours retain 7×7, documenting the revised time. Komi is 7 on 9×9 and 9 on 7×7.
2. Within each group train once on the largest multiple of 64 available, after a seeded shuffle. If a group provides fewer than 64 eligible positions, record a zero rate. On the chosen board take the minimum of the three trained-position rates per second, multiply by 1,800, round down to a multiple of 64 with a floor of 64. Use this many positions per block for all configurations. Record the full cost of collecting surplus games, shuffling, logging, updating and saving. The 12-hour pilot and one-week study are planning targets. Extend to finish the design as needed.
3. Restart from the assigned weights for the development training run. Evaluate its start and finish on disjoint development openings after publishing training. Check Base and controls, paired interfaces, full updates, memory, fresh-load predictions, opponent difficulty and model speed. Use the held-out evaluation engine for timing until pure seeds 1–3 are locked. Record failures. Diagnose invalid masks, output collapse, signs, inadequate optimizer steps or throughput on development seeds only.
4. Before study jobs, publish a dated lock with measured rates, selected board, positions per block, precise schedule, optimizer implementation, openings, token map, model and engine revisions, inference precision, batch ordering and reproducibility tolerances. Adjustments to this protocol require a prospective amendment. Any redesign after seeing study outcomes is exploratory. Preserve the originally registered analysis and all previous data.

## Learning and search

Use [Tromp–Taylor rules](https://tromp.github.io/go.html) with the board and komi above. Enforce branch-local positional superko, legal self-capture of groups and pass. After two consecutive passes score stones and surrounded empty points on the board as it stands. No resignation or conversion of an interruption to a draw. The referee supplies legal actions. Both interfaces receive the same board, turn, komi, size, last move and consecutive passes without chat templates or special-token injection. Tie the text input and output weights. Freeze them for adapter runs. Score each action under the restricted vocabulary or dedicated head, and train a scalar tanh value for the side to play.

Each search expands the root and completes 16 edge traversals from it. Use [the registered search equations](standardized-methods-review.md#what-the-two-searches-teach-qwen) and [Mctx](https://github.com/google-deepmind/mctx/tree/6c8e6b744fd87d4b1f478cee37284da5ff17c698). PUCT uses parent-and-sibling scaling, the configured exploration coefficient and 25% root Dirichlet noise with concentration 10 divided by the legal count per action. Sample and train from root visit fractions at temperature one. G uses sequential halving with at most eight distinct initial candidates, completed action values, the improved policy at interior nodes, a Gumbel recommendation for acting and the noise-free completed distribution for training. Never include illegal moves. Alternate signs at each edge. Track root diversity and numerical stability.

Use 16 blocks. Collect complete games with fixed actor weights. Shuffle and select the fixed count uniformly without replacement, train once, then discard the pool. Fit target cross-entropy plus squared outcome error. Update once per 64 positions with gradient accumulation, norm clipping at one and constant [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html). The initial choices in study.toml use larger steps for new heads than adapters and the smallest steps for full training to reduce destructive drift. They are pilot settings, with no claim of optimality. Use [LoRA](https://arxiv.org/pdf/2106.09685v2#page=4) rank 8 and scale 16/8 on full-attention queries and values and fused linear-attention QKV. Check for 30 modules and 1,351,680 adapter weights. Keep precision, learning rates, optimizer memory strategy and update count matched within each controlled contrast.

**Teacher interventions.** For C and D reload the corresponding A or B starting state and identical selected first-block positions in order. Change just the policy target to normalized legal [KataGo edge visits](https://github.com/lightvector/KataGo/blob/7c2d949c89872bcb040e8ee1189cd3193ee4a3bb/docs/Analysis_Engine.md#L230-L286) with full history, no symmetry pruning and 64-visit cap. Keep the observed outcome. Reject warnings about rules, illegal data and zero support. For E and F use the same teacher's complete games, actual actions and outcomes across both checkpoints and interfaces per seed. Sample early moves from teacher edge counts to diversify openings, then use its first recommendation. Specify this cutoff in the lock. Clear all first-block data before 15 fresh self-play blocks. Report teacher calls and time separately. Imitation changes both target type and state distribution.

## Matches and leakage

Generate distinct legal opening histories by a seeded rules-only sampler. Use four, six, eight and ten non-pass moves in equal numbers. Deduplicate histories and resulting positions across rotations and reflections. Keep development families disjoint. Lock 64 test openings. Play each as both colors with the same opponent random streams across jobs and checkpoints. Use fixed order and stable tie breaks. Disable noise. Direct play chooses the highest legal logit. Search-on play always uses the same standard PUCT, choosing the most visited move. Record the terminal score, all moves and inference settings.

| Setting | Rule | Role |
|---|---|---|
| Tactical | Maximize immediate captures, choose uniformly among ties and otherwise avoid own eyes | Primary |
| Classical | UCT with 128 completed traversals, exploration constant √2, uniform legal rollouts including pass and most-visited decision | Primary |
| Uniform | Every legal action including pass equally likely | Additional |
| Eye | Uniform among legal non-eye placements, otherwise pass | Additional |
| KataGo | Distinct evaluator network at 8 and 64 visits, full rules and history | Additional, average both settings first |

Use [the nested panel definitions](standardized-methods-review.md#fixed-opponents-and-test-openings). Score each endpoint in both modes on all settings, with first-block direct assessment on the primary pair only for A–F from released checkpoints. One point for a win, half for a draw, zero for loss. Report each opponent and color separately. Reuse an identical game only when inputs, order, model, method and random streams are verified identical. Keep distinct scheduled and executed counts. Reject duplicate or incomplete matches. Audit exact histories, canonical board symmetries, shared prefixes and common opening depth. Report sensitivity excluding overlapping opening families with the remaining denominator. Do not replace difficult cases or exclude overlaps from the primary analysis.

## Decision and uncertainty

For each Base A seed let $D$ equal the difference in match points between final and initial direct play across the two primary opponents. Compute $\Delta=100D/256$ percentage points. Count $\Delta\ge5$ on unrounded values, equivalently at least 13 additional match points. Count strictly positive and at least ten points descriptively in all three panels.

Test once at the end with all 18 independent Base A seeds. Use the [exact one-sided binomial test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html) against 0.5 at 0.05, with a separate exact two-sided 95% confidence interval. The upper tail at 13 successes is 0.048126. The [design calculation](standardized-methods-review.md#what-counts-as-improvement) gives power 0.8671 if the true probability is 0.8. The first three seeds are purely descriptive. Games, colors and opponents are not independent replications. Report all individual scores alongside the threshold count.

For the matched post-trained replication show the count and interval separately. Report post minus Base differences of initial scores, final scores and gains over 18 pairs. Use eight pairs within each secondary contrast. Contrast released A versus random A, each full start versus random full, A versus H, A versus X, B versus A, G versus A, C versus A, D versus B, E versus A and F versus B. For teacher effects compare first-block and final changes. For each checkpoint compare searched minus direct play. Show mean differences and [paired percentile bootstrap intervals](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html), resampling complete seed pairs 20,000 times at 95% with seed 4250211. Report small-sample limitations. No secondary contrast, new metric or favorable checkpoint changes the primary verdict.

**Failures.** Save at every block and within 15 minutes during long work. Resume the same job from a validated checkpoint or restart with its original seed and retain the invalid trace. Do not replace or drop a poor run. If a primary run is technically irrecoverable, give lower and upper success counts treating missing cases as failures and successes respectively. Withhold the confirmatory verdict. Identify incomplete pairs separately. Publish failures, missingness, compute costs, implementation revisions, every trained player and the release log.
