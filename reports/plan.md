# Training Qwen to play Go through self-play and MCTS

The [independent CPU review](reviews/independent-audit.md) checks the saved experiments against this plan. No training was resumed. The [original registration](preregistration.md) and [later language protocol](language-protocol.md) retain their separate decision rules.

<!-- begin hold -->
**2026-12-27 · All runs postponed. The primary Qwen player completed 31/32 self-play games and 4 AdamW updates to its LoRA parameters. The remaining game is saved through move 84. No head-to-head games have been played with this player. Nothing is scheduled to restart.** [Saved state](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/results/checks/language-postponed.json) · [What remains](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/reviews/59-postponement.md)
<!-- end hold -->

The [primary player](language-protocol.md) uses next-token probabilities after explaining the board. If it fails either majority, first try [training with proven pass outcomes](terminal-protocol.md). In either case test the [written digits](numeric-protocol.md) under the same learning rule against their own starting interface. Each English answer ends at Qwen’s own message boundary. [Current matrix](runs.md#one-reason-and-one-move).

The [CPU check](experiments/dev-language-post-S-terminal-02/experiment.md#before-training) tests the new pass targets on the shared starting block. The training trigger uses only the completed primary panels. It does not depend on the preview. [Implementation review](reviews/57-terminal-implementation.md) · [Run instructions](../docs/reproduce.md#conditional-training-with-proven-pass-outcomes).

**Accepted design · 26 December 2026.** The post-trained checkpoint runs first, followed by Base. This records the agreed plan at registration. Consult the [preregistration](preregistration.md) for precise rules, the [job register](../protocol/jobs.csv) for assignments, [progress](progress.md) for observed status and [amendments](amendments.md) for any later changes. Illustrative scores and durations in this document are hypothetical.

**Current goal · 27 December.** Make Qwen better at Go through self-play reinforcement learning with MCTS. Test this by playing the updated network against its own pre-RL checkpoint, with equal search and both colors. Keep failures, test Base and the earlier post-trained checkpoint, and require a fresh repeat of the first searched majority. [Order and definitions](runs.md#head-to-head-priority) · [Dated scope](amendments.md).

**Primary experiment · 27 December.** [Qwen as the neural network in AlphaZero](language-protocol.md) takes priority across the project. Follow [AlphaZero during training, search and inference](reviews/30-alphazero.md), including replay, self-play exploration and noise-free evaluation. Use AdamW with decoupled weight decay for LoRA in both language variants. At every new nonterminal position Qwen explains the position in English until it emits its end-of-message token. No artificial token or sentence limit. [Retired run](experiments/dev-language-post-L-02/experiment.md). Its tied vocabulary supplies the policy over legal moves and a scalar value via outcome words. MCTS chooses one move. Train only LoRA adapters on root visit distributions and signed game results. Compare the updated and starting players under equal search and measure both against uniform legal play. First use probability distributions over Qwen tokens, then have Qwen [write numeric scores and a numeric value](language-protocol.md#second-interface-written-numbers) as a separate experiment. The random Go heads belong to the earlier pilot only. [Run order](runs.md#one-reason-and-one-move) · [Decision rule](language-protocol.md#question-and-decision).

**Input and recovery · 27 December.** After a [memory failure](experiments/dev-language-post-L-sample-02/experiment.md), use a [list of the stones and explicit turn facts](reviews/36-board-prompt.md). Allow every explanation to end naturally. Reclaim memory after individual replies finish and save them for restart. Earlier game fragments remain excluded. The protocol keeps the original search comparison and fresh repeat.

**Ordinary training priority · 27 December.** If the three follow-up players fail to win a searched majority, bring the pure self-play Gumbel AlphaZero comparison forward. Start with the post-trained checkpoint, then Base if needed. Evaluate both sides with ordinary PUCT first. [Transfer from chess and decision rule](reviews/21-chess-transfer.md) · [Conditions and run IDs](runs.md#conditional-gumbel-training) · [Audit of the search and learning signals](reviews/24-gumbel-training.md).

**Original registered question.** Test whether Qwen plays Go better without search after learning from its own games. Compare the base and post-trained versions of Qwen3.5, the effect of pretraining and the extra strength gained by searching ahead.

**Execution update · 26 December.** Start with post-trained Qwen and tree search. Reinforcement learning alternates complete self-play games with parameter updates. Evaluate with search first, then compare the same checkpoints without search, as recorded in [the amendment](amendments.md).

**Development follow-up · 27 December.** After the [head-to-head losses](experiments/head-to-head/experiment.md), compare Base and the earlier post-trained checkpoint against their own original weights on fresh openings. Test changes separately and preserve both successes and failures. The [decision rule and held-back repeat](reviews/17-recovery-matches.md) keep these comparisons outside the registered study.

## In scope

- Run the full study separately on Qwen3.5-0.8B-Base and Qwen3.5-0.8B. Compare their starting strength, gains from self-play and final strength across 180 training runs.

- Use low-rank adaptation (LoRA) for all six conditions. For the primary pure self-play design, also train all language-model weights from each released checkpoint and from random initialization.

- Use standard AlphaZero’s Monte Carlo tree search (MCTS) for all six conditions. Repeat the primary condition with Gumbel AlphaZero at the same search budget. Use 9×9 Go, with 7×7 as the fallback.

- Aim for a 12-hour pilot. Run three matched seeds in each of the 20 configurations first. Reserve all 120 additional runs for the end, extending the schedule beyond one week as needed.

- Publish the preregistration before results in the [public GitHub repository](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go). Keep the code, reports, paper, results and interactive GitHub Pages site public. Provide a live training dashboard and publish reloadable models in the [public Hugging Face collection](https://huggingface.co/collections/BurnyCoder/learning-go-through-self-play-and-mcts-with-qwen-6b302d537f2cb348ec982765).

| Move output | Pure self-play | Relabel Qwen’s positions, then self-play | Imitate complete expert games, then self-play |
| --- | --- | --- | --- |
| Dedicated Go policy head | A · Primary test | C | E |
| Qwen’s language output | B | D | F |

**Implementation update · 27 December.** The [development schedule](runs.md#development-before-the-study-lock) specifies the independent post-trained A pilot, the one-block volume check for Base A, then checks of frozen weights, tied token moves and full updates. They use development seeds and separate initializations. The [prospective lock](../docs/reproduce.md#study-lock) records the settings before study play. The [opening replay](reviews/05-search-diagnostics.md) is exploratory and cannot change the denominator, order, success thresholds or opponent panels. [Execution review](reviews/06-study-lock.md).

**Additional development comparison · 27 December.** After the first fixed-opponent evaluation, play the trained post-trained pilot [against its own initial weights](reviews/16-head-to-head.md). Use fresh development openings in both colors with search first, then direct play. This exploratory comparison precedes the fixed-batch check and Base control. The original opponent panels and study order remain fixed.

**Pilot follow-up · 27 December.** Compare pre-update value errors on the [completed self-play blocks](experiments/dev-pilot-post-A-02/values.md). Inspect immediate winning passes in both self-play and the later pilot matches. Use the same signed rewards and the actual recorded prefixes, keeping counterfactual outcomes separate from official results. The [analysis timeline](reviews/10-development-values.md) records which outcomes were already known before each question. Publish the verified blocks as training continues. [Review and limits](reviews/11-pilot-outcomes.md).

## Base and post-trained Qwen

**Recovery update · 27 December.** The post-trained pilot resumed at the last verified training state following a failed write. [Both attempts](reviews/08-recovery.md) remain distinguishable in the audit. Only the retained trajectory supplies weights for further self-play. The registered schedule, seeds, volumes, search order and success thresholds are unchanged.

Use the matched small models from [Qwen’s public catalog](https://huggingface.co/Qwen/models?sort=created). Both players read the same text board. Verify that every board and move produces identical input tokens, with no chat template or extra reasoning text.

| Starting checkpoint | What Qwen has already learned | Comparison |
| --- | --- | --- |
| [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) | Pretraining only, according to the release description | Proposed primary test of learning from self-play |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | Pretraining followed by Qwen’s post-training | Separate repetition from the released post-trained model |

**What this tests.** Report who starts stronger, who improves more and who finishes stronger. Match seeds, new Go heads, training budgets, search settings, opponents and openings. Compare the two released checkpoints separately from the question of which weights to update during Go training.

**180 runs.** Each checkpoint has 82 runs with its own starting weights. Add 16 shared runs from random initialization. Verify that the random controls use the same architecture, input tokens and training procedure in both comparisons. Count each shared run once.

| Go training | Base | Post-trained | Shared random controls | Total |
| --- | --- | --- | --- | --- |
| Pure self-play, including controls and search comparison | 50 | 50 | 16 | 116 |
| Expert relabeling, then self-play | 16 | 16 | 0 | 32 |
| Expert imitation, then self-play | 16 | 16 | 0 | 32 |
| **Total runs** | **82** | **82** | **16** | **180** |

**How to read the comparison.** A stronger final score can coexist with a smaller training gain. For example, a rise from 30% to 37% finishes ahead of a rise from 20% to 32%, while gaining five percentage points less. These scores are illustrative.

## What the study will test

- **Primary question — learning through self-play.** Compare Qwen before and after training in full games with search disabled for both versions. This tests whether the player retains the improvement when it has to choose each move directly.

- **Pretraining.** Compare Base with a randomly initialized model of the same architecture. Match the training budget and which parameters can learn. Repeat the comparison with post-trained Qwen to measure the combined advantage of pretraining and post-training.

- **Playing strength with search.** Play against established Go engines with controlled compute budgets. Measure how much search adds by testing the same trained model with and without it.

**Match score.** Score each game as 1 for a win, ½ for a draw and 0 for a loss. For each training run in A, subtract its initial average score from the score at the fixed final checkpoint. Express this difference in percentage points. Report every run, including regressions.

**Proposed match schedule.** Use 64 opening positions with complete move histories. Play each as Black and White against every opponent setting. Reuse the same openings and opponent random seeds before and after training. Score each opponent separately and give each opponent equal weight within its panel.

**Primary threshold.** A run succeeds when its match score without search rises by at least 5 percentage points. Also report how often the gain is strictly positive and how often it reaches at least 10 points. These two descriptive thresholds cannot change the primary verdict. Calculate all three from unrounded scores.

**Example.** Moving from 100 to 113 match points in 256 games gives a gain of 100 × (113 − 100) / 256 = 5.08 percentage points. This counts toward the positive and 5-point totals, but falls short of 10. The three counts overlap.

### Evaluation opponents

**Primary panel.** Average the scores against a tactical bot that prioritizes immediate captures and a classical MCTS bot that simulates random continuations. The [capture tactics in Pachi](https://github.com/pasky/pachi/blob/master/playout/moggy.c) and [tree search in OpenSpiel](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/mcts.py) are references for their designs. Only this two-opponent average with Qwen’s search disabled determines primary success.

**Four opponents.** Add [uniform random legal play](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/bots/uniform_random.py) and [random play that avoids filling its own eyes](https://github.com/maxpumperla/deep_learning_and_the_game_of_go/blob/master/code/dlgo/agent/naive.py). An eye is an enclosed space that can help a group of stones survive. This average shows how the result changes when simpler opponents count too.

**Five opponents.** Add KataGo to the four above. Average its strength settings first so KataGo receives one fifth of the total weight. Also report each setting separately. Keep the evaluation network distinct from the teacher, and acknowledge that they belong to the same engine family. [GoBench](https://rolandgao.com/papers/gobench/gobench.pdf#page=3) evaluates multiple KataGo settings.

**Proposed game counts.** With 64 openings and both colors, the first two opponents contribute 256 games. The two random policies bring the count to 512. Two fixed KataGo settings bring it to 768 per checkpoint per search mode. Reuse the same match records across all three summaries. Report all three gain thresholds for every panel.

**Classical MCTS budget.** Start with 128 simulations per move. The [UCT selection rule](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/mcts.py#L117-L125) tries each unvisited move first. On an empty 9×9 board with 82 choices including pass, 16 simulations would never revisit an opening move. This opponent has its own budget independent of Qwen’s training search.

**Safeguards.** Check opponent difficulty on development openings, then lock the policies, search budgets and test openings before the main runs. Group rotations and reflections together. Check for overlap with training games, and report results separately by opponent and color. Record early passes and game lengths to help explain changes in strength.

### Replication and statistical test

**Paired seeds.** Preregister 18 independent seeds in a fixed order. Use the first three across all 20 configurations, then reserve seeds 4–8 for all 20 and seeds 9–18 for the two A configurations. These numbers denote positions in the seed list. Pilot and development seeds are separate.

**Proposed primary decision rule.** Test whether the chance of gaining at least 5 percentage points without search in Base A exceeds ½ on the fixed tactical and classical MCTS panel. Use a [one-sided exact binomial test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html) at 5%. With 18 independent seeds, at least 13 must succeed. At 13 successes the p-value is 0.0481. Fewer successes leave the hypothesis unconfirmed. Report early scores as preliminary. Test once at the end, including the first three seeds. Keep the remaining runs and analysis fixed regardless of early scores.

**Separate post-trained replication.** Apply the same scoring rule to the 18 post-trained runs. Report their success count and confidence interval separately. Estimate the difference in gains across all 18 matched pairs. Only the Base A test determines the primary verdict.

**Statistical power.** If the true probability of clearing the threshold were 80%, the [binomial probability](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binom.html) of detecting it would be 86.7% with 18 runs. This is a planning assumption. Report every score change and an exact confidence interval for the success probability. [Colas et al.](https://arxiv.org/abs/1904.06979) discuss power in reinforcement learning.

| Configuration group | Configurations | Seeds each | Runs |
| --- | --- | --- | --- |
| A · Standard AlphaZero with LoRA and dedicated Go heads, one per checkpoint | 2 | 18 | 36 |
| B–F · Five other LoRA conditions per checkpoint | 10 | 8 | 80 |
| Full training · Base, post-trained and random | 3 | 8 | 24 |
| Heads alone · Freeze each released checkpoint | 2 | 8 | 16 |
| LoRA on a frozen random backbone | 1 | 8 | 8 |
| Gumbel AlphaZero · Repeat A for each checkpoint | 2 | 8 | 16 |
| **Total** | **20** | | **180** |

**What counts as a run.** Each run trains one configuration from one starting seed. The 180 exclude pilots, development work and evaluation games. Each run has its own starting checkpoint. Replaying a checkpoint with or without search adds evaluation games.

### Where the training examples come from

[AlphaGo Zero](https://www.nature.com/articles/nature24270) learned from its own search decisions and outcomes. [LoGos](https://proceedings.neurips.cc/paper_files/paper/2025/file/87e4f12ba93d03011deb2a9d15535045-Paper-Conference.pdf#page=4) used expert Go records and KataGo analysis. The [literature review](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/b7eeff2dc3876ea3010b7da3da3e7553f87502d2/reports/literature-review.md) found a related 9×9 Qwen project with expert help. Whether small Qwen models improve through their own games alone remains open.

**Pure self-play first within each group of seeds.** Start with post-trained A, followed by Base A. Base A remains the primary statistical test. Train each player on its own search decisions and game outcomes. For every pure run, including late replications, start from the assigned original weights and exclude expert data and expert-trained checkpoints. Earlier Go exposure in either released model cannot be ruled out.

**Expert assistance.** For seeds 1–3 and then for seeds 4–8, finish and lock the corresponding pure runs before either expert experiment. For relabeling, an expert recommends moves for positions Qwen reached. For imitation, Qwen learns from the moves in complete expert games. Each experiment starts independently and continues with Qwen’s own self-play.

**Proposed comparison.** Within each checkpoint and move interface, start the pure and expert-assisted runs from identical weights for a given seed. Keep the board, rules, opponents, number of training updates and batch sizes fixed. Measure strength at the start, after the first training stage and after subsequent self-play. Report the extra cost of generating expert targets separately.

### Board size and fallback

**Start with 9×9.** Time complete self-play games and training updates on the local RTX 5070 Laptop GPU (about 8 GiB of memory) using separate pilot seeds. Switch the whole study to 7×7 if the measured rate projects too few games for the 12-hour pilot. Choose before inspecting scores.

**Proposed timing rule.** Using post-trained A after warmup, time three batches of 16 complete games with their training updates. Use the slowest batch to project 16 batches, or 256 games. Keep 9×9 if the projection is at most eight hours, leaving four hours for checks and evaluation. Otherwise time 7×7 the same way. If both miss the target, keep 7×7 and report a revised pilot duration before looking at win rates. Check Base on the chosen board and keep the budget identical. This measures feasibility. The study may need many more games for learning.

[GoBench](https://rolandgao.com/papers/gobench/gobench.pdf) tests language models in full 9×9 games against opponents that include KataGo. [SAI](https://arxiv.org/pdf/1809.03928#page=3) demonstrated self-play on 7×7 with a small convolutional network. [KataGo](https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md) has trained on both sizes. Qwen’s game rate on this hardware is unknown.

**Proposed rules.** Adapt [Tromp–Taylor rules](https://tromp.github.io/go.html) to the chosen board. Count stones and surrounded empty points, forbid plays that repeat an earlier board, allow self-capture where that rule permits it, and end after two consecutive passes. A tie counts as half a match point. Give White 7 compensation points on 9×9 or 9 on 7×7, following [KataGo’s opening book estimates](https://katagobooks.org/). Use the same referee throughout.

## How Qwen chooses moves

Test both designs, starting with dedicated Go outputs. Suppose Black can capture a white stone by playing D5. In both designs, Qwen reads a text representation of the position. The rules engine tracks the game history and excludes illegal moves.

| Design | How Qwen scores D5 | How it evaluates the position |
| --- | --- | --- |
| First, dedicated Go outputs | A new policy head scores D5 alongside every other point and pass. | A value head estimates the expected result for the player to move. |
| Second, Qwen’s language output | Qwen’s existing output layer scores a token assigned to D5. Each point and pass has its own token. | The same type of value head estimates the result. |

The first design follows [AlphaZero’s policy and value outputs](https://arxiv.org/pdf/1712.01815#page=2). For the second, verify that each move code is a distinct single token in the actual prompt. This gives both designs one forward pass per position. A move code can stand for D5 even when the literal text `D5` takes several tokens.

**What the comparison measures.** Both designs learn from search during training and choose legal moves directly in the primary evaluation. This tests play with a rules engine. It does not establish that Qwen can explain its moves or follow all the rules unaided. [Carta et al., Appendix B.3](https://proceedings.mlr.press/v202/carta23a/carta23a.pdf#page=19) compared output layers in a navigation task. Whether their findings extend to Go is open.

### Self-play search

**Start with post-trained Qwen and standard AlphaZero search.** Use self-play reinforcement learning. Search supplies the move targets and completed games supply rewards. Use the updated model for each new block. Train A through F with this search during self-play and use Gumbel AlphaZero for a matched repeat of A. Evaluate with search first, then test direct play on the same checkpoints for the primary learning assessment.

| Training method | How it explores moves | What Qwen learns to predict |
| --- | --- | --- |
| [Standard AlphaZero](https://arxiv.org/pdf/1712.01815#page=3) | Select moves using the model’s move probabilities, expected outcomes and visit counts. | Each move’s share of visits from the current position. |
| [Gumbel AlphaZero](https://openreview.net/pdf?id=bERaNdoegnO) | Sample distinct candidates, then spend more trials on the most promising ones. | A distribution combining the model’s predictions with values estimated by search. |

**Proposed matched budget.** Use one initial network evaluation and 16 simulations per move, with up to eight initial candidates for Gumbel. Match starting weights, seeds, training positions processed, optimizer updates, rules and evaluation. Record actual network calls and elapsed time. The comparison tests each complete search method, including how it explores moves and generates targets. Check the targets against [DeepMind’s reference code](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/policies.py#L104-L215).

**Training example.** Suppose standard AlphaZero visits D5 eight times in 16 simulations. Its policy target for D5 is 8/16 = 50%. The value target is the actual game outcome from the current player’s perspective, +1 for a win, 0 for a draw and −1 for a loss. Fit move probabilities by cross-entropy and value by squared error. Alternate batches of self-play and updates on one GPU as in [Pgx](https://proceedings.neurips.cc/paper_files/paper/2023/file/8f153093758af93861a74a1305dfdc18-Paper-Datasets_and_Benchmarks.pdf#page=28).

### Fine-tuning and controls

**LoRA for A through F.** Keep Qwen’s original weights fixed. Train [small updates within the model](https://arxiv.org/abs/2106.09685) and the value head in every condition. Train the new policy head in A, C and E. Use Qwen’s existing output layer in B, D and F.

**Checkpoint controls.** Use the [Qwen3.5 base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) and [post-trained checkpoint](https://huggingface.co/Qwen/Qwen3.5-0.8B) in separate runs. Use bfloat16 for their language weights and freeze their tied input and output weights during LoRA. Compare with training just the new Go heads on a frozen backbone. Include adapters on a randomly initialized frozen network as a control for pretraining.

**Matched full training.** Repeat A with all language weights and Go heads trainable. Start separately from Base, post-trained Qwen and a random initialization of the same text architecture. Match the optimizer, effective batch size, update count, search budget, seeds and evaluation across all three. No vision inputs enter the study.

**Local memory constraint.** Each [Qwen3.5 checkpoint](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/main) stores about 1.75 GB of weights including vision. For a rough text-only estimate, [standard mixed-precision Adam accounting](https://huggingface.co/docs/transformers/main/en/model_memory_anatomy) gives 800 million parameters × 18 bytes ≈ 13.4 GiB before activations. Test [8-bit optimizer states](https://huggingface.co/docs/bitsandbytes/en/optimizers), small batches and gradient accumulation. If needed, [move optimizer state to CPU memory](https://huggingface.co/docs/transformers/main/en/deepspeed) in every matched run. Measure peak usage and speed in the pilot.

### Training schedule and comparisons

**Three seeds for every configuration first.** Complete all 36 pure runs for the first three seeds, including controls and ablations. Follow them with 12 relabeling and 12 imitation runs. Publish and review all 60 results before starting any fourth seed. [Training runs can differ across seeds](https://arxiv.org/pdf/1709.06560#page=4), so use this first comparison to show preliminary results across the entire study.

| When | Seeds in the fixed list | Configurations | New runs | Evaluation games before reuse |
| --- | --- | --- | --- | --- |
| Initial comparison | 1–3 | All 20 | 60 | 193,536 |
| Final replication | 4–8 | All 20 | 100 | 322,560 |
| Last runs | 9–18 | Base A and post-trained A | 20 | 66,560 |
| **Total** | | | **180** | **582,656** |

**Final replication.** Keep the last 120 runs until all methods have been tested, documented and reviewed. Repeat the pure and expert experiments for seeds 4–8, then finish the two A configurations. Start every new seed from the assigned starting weights, with no transfer from earlier seeds.

**Compare expert gains.** Within each starting checkpoint, compare C minus A and D minus B for relabeling. Compare E minus A and F minus B for imitation. Use matched seeds, scores, opponents, rules and search settings. Report each comparison separately. Comparing imitation with relabeling changes both the source of the positions and the training targets.

**Training time.** If self-play and updates average two hours per run, 180 runs take 360 hours on one device. At eight hours each they take 1,440 hours. These examples exclude evaluation, pilots, expert data generation, publishing and interruptions. Use measured rates from the pilot to estimate each cost separately.

**Proposed evaluation workload.** Initial and final checkpoints across 180 runs, with search off and on, require 180 × 2 × 2 × 768 = 552,960 games. Testing the 116 A–F runs after block one adds 116 × 256 = 29,696 games on the primary panel without search. The total is 582,656 scheduled games before reusing verified identical matches.

### Expert training details

**Relabeling proposal for C and D.** Save the first batch of complete games before updating Qwen. Within each starting checkpoint and seed, match A’s positions to C and B’s positions to D. Train A and B on their own visit distributions. For C and D, restart from the matching initial weights. Replace just the move targets with normalized [KataGo root edge visits](https://github.com/lightvector/KataGo/blob/master/docs/Analysis_Engine.md#analysis-response-format) over legal moves including pass. Keep the original game outcomes for value training.

**Imitation proposal for E and F.** Have the same version of [KataGo play complete games](https://github.com/lightvector/KataGo#other-commands) under the study rules. Use the same selected positions, played moves and final results for E and F across both starting checkpoints within each seed. Comparing imitation and relabeling tests a change in both positions and target format.

**Common safeguards.** Use a fixed teacher compatible with the selected board. Provide the exact move history, rules and compensation for White. Keep evaluation games out of Qwen’s training and expert labeling. Earlier exposure during pretraining cannot be ruled out. [KataGo’s specialist network](https://katagotraining.org/extra_networks/) is for 9×9 only. For a 7×7 study use a [network trained across board sizes](https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md).

**Proposed training budget.** Use a timing pilot to set a common number of training positions and optimizer updates. Publish the exact counts before inspecting study results. Divide training into 16 equal blocks. For the first block, A and B learn from their own search, C and D use expert move labels on the same positions, and E and F imitate complete expert games. The remaining 15 blocks use each model’s own self-play. This tests early expert help with a fixed training budget.

**Example budget.** If the pilot supports 65,536 positions and a batch of 64 positions per update, every run receives 1,024 updates. The first 4,096 positions account for 64 of those updates. Finish games to score outcomes, then apply a seeded shuffle to select the required positions. Discard the first block from the training pool before the next block. Treat these numbers as an illustration until the pilot.

**Proposed teacher settings.** Start with a fixed KataGo model and a cap of 64 visits per position for both expert methods. Verify the [analysis settings](https://github.com/lightvector/KataGo/blob/master/docs/Analysis_Engine.md) preserve full history and the study rules. Report actual teacher visits, learner simulations, reused examples and hardware time. Equal training examples can still cost different amounts of compute.

## Implementation milestones

| Milestone | What must be ready |
| --- | --- |
| Before any results | The [three reviews](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/tree/b7eeff2dc3876ea3010b7da3da3e7553f87502d2/reports) are available in the public repository. Preregister the analysis, seed list, failure rules and complete run matrix on GitHub. |
| Before running Qwen | Push the code and tests. Verify the Go rules, training loop, scoring and restart procedure with scripted games. Publish the initial paper, reports and site with results marked pending. |
| Pilot | Start with one post-trained A development seed, then check Base A. Lock one board and one training budget for all runs. Check learning, memory, evaluation speed, storage and recovery. Verify compatibility across checkpoints. |
| Initial comparison · 60 runs | Complete 36 pure self-play runs, 12 relabeling runs and 12 imitation runs. Evaluate, publish and review three seeds for every configuration. |
| Final replication · 120 runs | Add five seeds to all configurations. Finish with ten more seeds for each A configuration. Include all planned seeds in the final analysis. |
| Final audit | Reproduce match scores from saved moves, reload published models and rebuild the paper, README and website from the same records. Include failed and negative results. |

**During training.** Show the game, full model inputs and outputs, moves, losses, scores and resource use on a live local dashboard. Retain timestamped logs and resumable checkpoints. Report progress, costs and updated forecasts in chat and the project reports.

**After each training and evaluation.** Plan for 360 study releases plus the pilot and preparation. Check public access to each GitHub release, the models and examples in the collection, and the interactive GitHub Pages site while signed out. Keep the paper, diagrams, reports and comparisons current. Repeat independent checks at each stage. The first release precedes model inference.

# Implementation and verification

Start with one question. When Qwen chooses moves without looking ahead, does it play better after training on its own games? The first working system must play a legal game, learn from it, resume after a restart and reproduce the score from the saved moves.

Run 180 training jobs across 20 configurations. Use the same design for Qwen3.5-0.8B-Base and Qwen3.5-0.8B, with two shared random controls. Build the evaluation and release tools in sections 6 and 8 alongside the game code so both work before the pilot.

## 1. Publish the research design before results exist

**Reviews completed on 26 December 2026.** The [literature review](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/b7eeff2dc3876ea3010b7da3da3e7553f87502d2/reports/literature-review.md) checks studies of language models playing Go against released data. The [state-of-the-art review](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/b7eeff2dc3876ea3010b7da3da3e7553f87502d2/reports/state-of-the-art-review.md) compares small-board systems and the Qwen releases. The [methods review](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/b7eeff2dc3876ea3010b7da3da3e7553f87502d2/reports/standardized-methods-review.md) gives test cases for the rules, searches, training data and statistical analysis.

| Reference | What to reuse or check |
| --- | --- |
| [AlphaZero](https://arxiv.org/pdf/1712.01815) and [OpenSpiel](https://github.com/google-deepmind/open_spiel/blob/master/docs/alpha_zero.md) | Compare legal move priors, tree search, training targets and outcome signs. |
| [Gumbel AlphaZero](https://openreview.net/pdf?id=bERaNdoegnO) and [Mctx](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/policies.py) | Verify candidate selection, simulation allocation and improved policy targets. |
| [MiniZero](https://arxiv.org/pdf/2310.11305#page=5) and [Pgx](https://proceedings.neurips.cc/paper_files/paper/2023/file/8f153093758af93861a74a1305dfdc18-Paper-Datasets_and_Benchmarks.pdf#page=28) | Check small-board experiments and how to batch multiple games. Estimate Qwen’s throughput locally. |
| [LoGos](https://huggingface.co/YichuanMa/LoGos-7B), [GoBench](https://rolandgao.com/papers/gobench/gobench.pdf) and [KataGo](https://github.com/lightvector/KataGo/blob/master/docs/Analysis_Engine.md) | Separate expert training from learning through self-play. Check full-game evaluation and engine settings. |

**Freeze the design.** The [public GitHub repository](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go) contains the reviews. Next, preregister the study before collecting results. Record the hypotheses, seed list, test families, fallback, pilot rules, failures and analysis in `reports/preregistration.md`. Publish it with the reviews, detailed README, `reports/plan.md`, `reports/runs.md` and `reports/progress.md`. Track amendments separately and preserve each prior revision.

**Check the first release.** Verify the remote commit and timestamp. Confirm that the two A configurations have the same 18 seeds and each of the other 18 uses the same eight predefined seeds. Verify that every configuration starts with the same three seeds drawn from the eight. Require exactly 60 initial and 120 later jobs, each unique by starting weights, condition and seed. Keep pilot seeds disjoint. Independently review the design against the [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist) and save objections, fixes and unresolved risks in `reports/reviews/`.

## 2. Build the first working game

**Set up the project.** Use [uv init](https://docs.astral.sh/uv/concepts/projects/init/) in the working directory, a local `.venv`, a locked environment and a private `.env`. Use shared model and dataset storage under a shared data volume. Keep run data and temporary files separate by project. Prefer local GPU execution and try WSL if a required library lacks Windows support.

**Write tests first.** Put a thin command runner over the modules in `src/`. Write the expected cases in `tests/` before each implementation. Explain the assumptions and source references beside the code. Commit each feature on its own branch and merge it by pull request. Push the core code and tests before running the first checks.

| Component | What it owns | What must pass |
| --- | --- | --- |
| Go referee | Board, turn, full history, compensation, pass count, legal moves and final result | Replay captures, ko, longer repetitions, legal group self-capture, forbidden repetition, two passes, neutral space, ties and both board sizes. |
| State encoder | Fixed board rows, side to play, board size, compensation, last move and consecutive passes | Round-trip every coordinate and pass. Verify the legal mask against the referee after every move and symmetry. |
| Qwen interface | Scores for each point and pass, plus a value for the side to play | Return 82 scores on 9×9 or 50 on 7×7. Give illegal moves zero probability and normalize the rest. |
| Search | A separate tree per game and a batch of positions to score together | Compare one game at a time with the same games in a batch. Verify visits, sign changes and terminal rewards. |
| Trainer | Complete games, selected examples, updates and checkpoints | Trace each target back to a game, move, actor version and search. Check exactly which parameters changed. |
| Match runner | Opening history, players, colors, search setting, budgets and seeds | Replay the saved game independently. Recover the exact score, panel and before/after pairing. |

**One move through the system.** The referee accepts D5 for Black. The model supplies move scores and a value. Standard search chooses D5 in eight of 16 root visits, giving D5 a training target of 0.5. If Black ultimately wins, the value target here is +1. At White’s next turn it is −1. A direct evaluation uses the highest scoring legal move without expanding a tree.

**Guard against rule errors.** Follow [Tromp–Taylor](https://tromp.github.io/go.html) on the chosen board. Preserve the initial empty board and all subsequent positions on each simulated path. A pass is exempt from the repeated-board ban. Score the board as it stands after two passes. Disable resignation. If a safeguard stops a game, keep the trace and resume or investigate it. Never convert a timeout to a draw.

**Cross-check independently.** Compare capture and area counts with [sgfmill](https://mjw.woodcraft.me.uk/sgfmill/doc/1.1.1/boards.html), applying the history rule and White’s compensation separately. Test two identical boards with different forbidden moves. Keep search caches separate when histories or model versions differ. The text may omit distant history, so report the help provided by the rules engine.

## 3. Implement the two move outputs and both searches

**Share one input.** Pin the [base revision](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/tree/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68) and [post-trained revision](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) separately. Use the [text model](https://huggingface.co/docs/transformers/en/model_doc/qwen3_5#transformers.Qwen3_5ForCausalLM) for both, excluding vision inputs and chat formatting. Use the last real input token’s hidden state for the value head and dedicated policy head. Keep coordinates, pass, prompt and value convention identical.

**Check the release descriptions.** The [base repository](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) describes its weights as pretrained only, although a later overview field lists both stages. The [post-trained release](https://huggingface.co/Qwen/Qwen3.5-0.8B) identifies that base as its parent. Record this discrepancy and limit the inference to the difference between these two released checkpoints. It cannot isolate any single step of post-training.

**Test the tokenizers.** The [base tokenizer](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/blob/main/tokenizer_config.json) and [post-trained tokenizer](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/tokenizer_config.json) use different end markers. Disable automatic special tokens and chat templates. Assert identical token IDs for complete board inputs and every action including pass. If any differ, use a verified common encoding and repeat the check before training.

**Match the comparison.** Pair all 18 condition A seeds across the two Qwen3.5 checkpoints. Initialize new heads and adapters identically within a pair. Keep the two self-play streams independent after initialization. For expert relabeling, use the matching checkpoint’s own positions. For imitation, share the same expert games by seed.

**Shared controls.** Use the same random text backbone per seed in two configurations. One freezes the random weights and trains LoRA and the heads. The other trains the whole text model and heads. Verify that both checkpoint comparisons reference exactly the same control jobs, including token IDs and training settings. Count the resulting 16 jobs only once. If the specifications differ, correct the mismatch before launching.

**Verify the language output.** Choose existing single tokens for all actions, verify each against the actual prompt suffix and freeze the mapping before scoring. Compare the selected output rows with the same entries in the full vocabulary scores. Restrict the softmax to legal moves. A change in the token mapping or readout can affect the result. This comparison measures a constrained action interface.

**Test trainability.** Propose [LoRA](https://arxiv.org/pdf/2106.09685v2#page=4) with rank 8, alpha 16 and zero dropout. Target `q_proj` and `v_proj` in the six full-attention layers and `in_proj_qkv` in the 18 linear-attention layers. The first projection also updates a gate, and the fused projection can update keys. Check [the expected 30 modules and 1,351,680 adapter weights](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/b7eeff2dc3876ea3010b7da3da3e7553f87502d2/reports/standardized-methods-review.md#which-parameters-learn) before counting the Go heads. Match initialization across checkpoints and keep tied vocabulary weights frozen.

**Check memory during the pilot.** After the first A pilot and its evaluation, test bfloat16, activation checkpointing, small batches and gradient accumulation. For all full-training runs, try [8-bit optimizer states](https://huggingface.co/docs/bitsandbytes/en/optimizers) and then [CPU offload](https://huggingface.co/docs/transformers/main/en/deepspeed) if needed. Verify a complete update, reload and second update for each method on development seeds. Record peak memory. Match settings across all full-training comparisons.

**Standard search.** Use AlphaZero-style selection with [Mctx’s default value scaling](https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/qtransforms.py#L48-L85). Test an empty board with uniform priors, zero returns and no noise. The first 16 simulations should reach 16 distinct actions. The [worked example](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/b7eeff2dc3876ea3010b7da3da3e7553f87502d2/reports/standardized-methods-review.md#primary-search-and-first-visits) shows how a different scaling can send all visits to one move. Mix Dirichlet noise into legal root moves for self-play only. Sample from visits and save normalized visits as targets. Test pass and terminal moves.

**Gumbel comparison.** Use the [Mctx reference](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/policies.py#L104-L215) for root sampling without replacement, [sequential halving](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/seq_halving.py) and interior choices. Compare the action and the target separately with reference fixtures. The target uses the prior logits plus transformed action values, with estimates filled in for unvisited actions. Test fewer than eight legal choices.

**Common budget.** Use one root evaluation and 16 simulations per move. Count terminal visits and actual forward passes separately. For the main search-on evaluation apply the same standard search to every checkpoint, including Gumbel-trained models. Choose the most visited move with a fixed tie rule. This isolates differences in training when comparing methods.

**Training test.** Fit the legal move distribution using cross-entropy and the game outcome using squared error on a value bounded between −1 and +1. Check loss and gradients against a hand-computed tiny example. Verify that only allowed weights change. Record the optimizer, rates by parameter group, schedule, regularization, noise, tie rules and sampling conventions in the versioned configuration.

## 4. Make execution observable and safe to resume

**Save a complete record.** Give each example a run, block, game and move ID. Store the full move history or a reconstructable game reference, legal mask, scores, value, target source and outcome. Keep raw records in `results/`. Write full timestamped prompts and outputs to the terminal and rotated files in `logs/`, including any batched calls.

**Show live progress.** Display the board, prompt, legal move probabilities, search visits, value, chosen move, outcome, training losses, completed games and development scores. Include model loading, errors, time, GPU utilization and memory, CPU, RAM, storage and cost. Keep development scores distinct from the locked evaluation. Monitor long jobs periodically in chat and `reports/progress.md`. Report counts separately for the first 60 runs, the last 120 and the full study. Show the next check and the basis for the current time estimate.

**Resume after interruption.** Follow [PyTorch’s checkpoint guidance](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html). Save weights, optimizer, scheduler, any scaler, random states, sampler, game and update cursors, active positions or replay instructions, and publication status. Use two rolling snapshots with an atomic pointer and checksums. Propose a maximum 15 minutes between recovery points plus every block boundary.

**Prove recovery.** Interrupt a mock job during play, an update, evaluation and upload. Restore it and compare with an uninterrupted job on the pinned setup. Require exact game IDs, pairings, step counts and scores, with a declared tolerance for floating-point outputs. Detect a corrupt newest snapshot, double counting and an incompatible configuration. Repeat with the real pilot after publication.

**First release before any model calls.** Run the pushed tests with a scripted player, synthetic fixtures and a mock teacher. Replay one complete game through the user command and inspect its logs. Audit the code and reports independently. Publish the full pipeline, setup guide, pending results, paper draft, live monitor and public site through GitHub, GitHub Pages and the Hugging Face collection before model inference, training or long tests.

**Proposed commands.** Expose `uv run go-study` with `plan`, `pilot`, `train`, `resume`, `evaluate`, `report` and `publish` subcommands. The plan command validates the matrix without running a model. Each command reads a versioned configuration and records its inputs, outputs, run ID and completion state.

## 5. Calibrate on separate pilot seeds

**Implementation note · 27 December.** The [fixed-batch protocol](reviews/07-fixed-batch.md) states the specific examples, stopping rule and acceptance criteria before attempting the check. It follows publication of the pilot evaluation. Its [separate worker](../src/go_study/fit_run.py) never transfers fitted weights or training data to a new run. The [verification command](../docs/audit.md#fixed-batch-diagnostic) can reconstruct the decision from the archived predictions and games.

**First pilot.** Start with post-trained A alone. Run a short warmup on 9×9, then time three groups of 16 finished games with updates and full logging. [Synchronize the GPU](https://docs.pytorch.org/docs/2.16/generated/torch.cuda.synchronize.html) at timing boundaries. Hide scores during board selection. Record raw games, generated positions, selected positions, optimizer examples and seconds separately.

| Decision | Proposed rule | Evidence before proceeding |
| --- | --- | --- |
| Board size | Multiply the slowest group time by 16. Keep 9×9 at eight hours or less. Otherwise repeat on 7×7. | Publish all batch timings. If both exceed eight hours, retain 7×7 and extend the estimate. |
| Positions per block | For each group, divide examples actually trained on by elapsed seconds. Multiply the lowest rate by 1,800 seconds. Round down to a multiple of 64, with a minimum of 64. | Time one whole block at this volume, including any surplus games, shuffling, updates, logs and checkpoint writes. |
| Study budget | Use 16 equal blocks at the chosen volume and one optimizer update per 64 examples. | Publish the actual counts, measured block time and any overrun. Keep every training configuration on the same budget. |

**A fresh batch in each block.** Freeze the actor weights until enough complete games have finished. Shuffle positions with a recorded seed and select the required count without replacement. Train once on each selected example. Preserve surplus data for audit, clear the training pool and generate the next block with the updated model. Measure how much work is discarded.

**Check that learning is possible.** Aim for one pilot seed and simple evaluation within 12 hours. Verify the model can fit a tiny fixed batch, that both heads receive gradients, and that policy entropy, pass rates, game lengths and value error make sense. A 256-game projection measures feasibility alone. [MiniZero](https://arxiv.org/pdf/2310.11305#page=5) describes much larger training schedules for different networks.

**If the pilot fails.** Diagnose the referee, masks, value signs, search, update sizes and input encoding before spending more compute. Try fixes and a longer schedule only on separate development seeds. Retain the failed attempts. Publish a dated amendment before starting study seeds if the budget or training recipe changes. Keep plausible negative outcomes.

**Forecast the full queue.** Save the initial A checkpoint. Train the first pilot seed, publish it, then evaluate its initial and final checkpoints on development openings and publish again. Run the shortest controls that fit within an hour. Verify that Base A completes the same block size on the chosen board. Keep the training budget fixed across the pair. Measure both evaluation modes on development openings against each opponent setting, including contention with KataGo. Measure disk use and publication time. Use the evaluation engine as a rough cost proxy until the first 36 pure runs are locked. Time the teacher separately at that point. Update projections with real timings as each new method runs.

**Freeze the study.** Publish the selected board, rates, opening list, seed list, opponents, software and network revisions, all training settings and evaluation rules in a dated protocol lock. Refresh both remote releases. The pilot and any tuning runs remain outside the study count. Further exploratory repairs get a separate label and report.

## 6. Lock the matches and scoring code

**Opening set.** Propose 64 legal, distinct opening histories per board, generated from fixed seeds by a rules-only sampler. Use four, six, eight and ten non-pass opening moves in equal numbers. Group histories and resulting positions across rotations and reflections. Keep development and test families disjoint. Replay the full prefix for every game.

**Leakage checks.** Keep evaluation files outside all learner and teacher inputs. Check exact and symmetry-related overlaps with generated training games and positions. Report unavoidable common prefixes, overlap counts and a sensitivity analysis on unaffected openings. Never choose new openings to replace difficult losses. Earlier exposure during pretraining remains unknown.

**Fixed opponents.** Propose a tactical bot that maximizes immediate captures, breaking ties with a seeded choice and otherwise using eye-avoiding random play. The classical opponent uses 128 UCT simulations, random legal rollouts and no neural evaluator. The two simpler bots sample uniformly with pass, or avoid filling their own eyes and pass when no suitable play remains. Test each policy against scripted positions.

**[KataGo](https://github.com/lightvector/KataGo/blob/master/docs/Analysis_Engine.md) as opponent.** Propose 8 and 64 visits with a network distinct from the teacher. Lock the exact engine, weights, threads, symmetry and rule settings. Record any nondeterminism, final move and actual visits. Abort on rule substitution or an illegal move. Keep all six opponent settings fixed across checkpoints.

**Paired matches.** Key every game by board and opening history, color, frozen opponent and budget, match seed, player checkpoint and inference settings. Compare the same pairings before and after. Keep the primary panel’s opponent random streams fixed across runs. Reorder and resume a test slice to confirm identical primary moves and scores. Reuse a game only after verifying identical model parameters, inputs, inference procedure, opponents and random streams. Report scheduled and executed games separately.

| Evaluation | Calculation | Scheduled games |
| --- | --- | --- |
| Initial and final, direct moves | 180 runs × 2 checkpoints × 64 openings × 2 colors × 6 settings | 276,480 |
| Initial and final, standard search | Same schedule with search enabled | 276,480 |
| First block, direct moves | 116 runs in A–F × 64 openings × 2 colors × 2 primary opponents | 29,696 |
| **Total before verified reuse** | Excludes pilots and debugging | **582,656** |

**Check both sets of 116.** The 116 pure runs include A and B plus 64 controls or search comparisons. The 116 first-block evaluations cover A–F, including 64 assisted runs. Only the 52 runs in A and B belong to both sets. Verify eligibility using the condition ID.

**Primary calculation.** At the fixed final checkpoint, subtract each Base A seed’s initial match points from its final points across 256 direct games. Multiply by 100 and divide by 256. At least 13 additional match points meet the five-point threshold. A gain of 12½ fails. Use unrounded values, and test that repeated records and incomplete panels are rejected.

**Decision and uncertainty.** Count Base A seeds meeting the threshold. Compute the [exact one-sided binomial test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html) against ½ once at the end, using all 18 complete Base A seeds including the first three. Confirm that 12 fails and 13 passes at 5%. Report an exact two-sided 95% interval separately. The probability concerns fresh training seeds on these fixed matches. Games and repeated checkpoints are dependent.

**Show what would count against learning.** Fewer than 13 successes leave the primary claim unconfirmed. An upper confidence limit below ½ would weigh against the claim. If search helps but direct moves do not improve, report that distinction.

**Secondary comparisons.** Show all thresholds and panels at the endpoints. Use eight common seeds for control comparisons. Evaluate each released checkpoint against random within LoRA and full training. Compare A with heads alone, A with B, standard with Gumbel, and search on with search off. Contrast Base with random to estimate the benefit of pretraining. Post-trained versus random includes both training stages.

**Post-training comparison.** Propose Base A as the single confirmatory test. Report the post-trained A success count and interval separately. For each of the 18 pairs, subtract the base model’s gain from the post-trained model’s gain. Report mean paired differences in gains, initial scores and final scores. Use [paired bootstrap intervals](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) by resampling whole seed pairs together. Never pool the 36 runs into one binomial test.

**Example.** If the base model rises from 20% to 32% and its post-trained counterpart rises from 30% to 37%, the latter finishes five points ahead but gains five points less. This is a hypothetical illustration of why final strength and improvement are separate outcomes.

**Expert comparisons.** For each starting checkpoint, after block one and at the end, compare C with A, D with B, E with A and F with B on the primary panel. Report each paired difference in change from initialization. Compare the two interfaces’ gains within each source of expert data. Show per-seed values and descriptive 95% intervals by resampling paired seeds as units. Flag the limits of eight pairs. Keep all secondary analyses descriptive.

## 7. Run the study in dependency order

**Initial comparison.** Train and evaluate post-trained A first and Base A second. Include quick checks, the alternative output, controls in order of measured cost and ablations. Complete three seeds for every pure configuration before the two expert experiments. Include publication and independent review throughout.

| Stage | New runs | Cumulative runs | Required evidence |
| --- | --- | --- | --- |
| First post-trained A seed | 1 | 1 | Verify the training and evaluation releases. This seed counts toward the initial three. |
| Remaining pure runs for seeds 1–3 | 35 | 36 | Verify three seeds in each of 12 pure configurations. Lock results and retain A and B starting weights, games and first-block samples. |
| Relabeling for seeds 1–3 | 12 | 48 | Check the teacher targets against the matching A or B positions. |
| Imitation for seeds 1–3 | 12 | 60 | Verify all 20 configurations have three reviewed seeds. Publish the initial comparison. |
| Final replication, pure runs for seeds 4–8 | 60 | 120 | Verify clean starts. Lock new pure results and archive the matched samples. |
| Relabeling for seeds 4–8 | 20 | 140 | Match positions separately for every checkpoint, output and seed. |
| Imitation for seeds 4–8 | 20 | 160 | All 20 configurations now have eight matched seeds. |
| Base A and post-trained A for seeds 9–18 | 20 | 180 | Both A configurations reach 18 seeds. Run the prespecified final analysis and audit. |

**Enforce the order.** The scheduler must reject a fourth study seed until the initial 60 training runs, evaluations, releases and reviews are complete. Keep seeds 9–18 pending until the 160 jobs for seeds 1–8 are complete. Test both boundaries after a restart. Count every initial seed once.

**Protect later replications.** Keep the preregistered seed order, hyperparameters, evaluation set and analysis fixed across both stages. Report early results as descriptive. Never select which configurations continue based on early scores. Document technical failures and amendments separately.

**Prevent expert leakage.** For every later pure run, restore the pinned starting weights or prescribed fresh random initialization. Start with empty replay data and separate caches. Reject any expert games, teacher labels or earlier trained weights in a pure job. Preserve the matching pure games for relabeling within the same seed group.

**Relabeling.** For each matched checkpoint and seed, restart C from A’s initial weights and D from B’s. Match their first-block positions exactly. Change only the policy targets to normalized legal [KataGo root edge visits](https://github.com/lightvector/KataGo/blob/master/docs/Analysis_Engine.md#analysis-response-format) from final responses. Include pass, reject zero total mass and keep the original outcome. Verify exact move history, compensation and rules. Disable symmetry pruning when it would collapse distinct move targets.

**Imitation.** Start E and F from their corresponding initial checkpoints. Have the same teacher play full games under the same rules and 64-visit cap. Supervise the actual played move and final result. Use recorded game seeds and an explicit opening sampling policy to avoid generating identical games. Verify the chosen positions, played moves and outcomes match between E and F and across the two released checkpoints within each seed.

**After the first block.** Clear every teacher example. Train the remaining 15 blocks on each player’s own search and outcomes. Compare the actual teacher visits, number of generated games, learner updates and elapsed time. Changing the position source and label type together limits what the imitation comparison explains.

**Failures.** Resume interrupted jobs with the original seed. Keep unsuccessful learning runs in the analysis. Record irrecoverable technical failures and missing pairs. Never relabel a failed seed or silently draw another. If a Base A run remains incomplete, withhold the confirmatory verdict and show bounds treating missing runs first as failures and then as successes.

## 8. Publish, audit and reproduce every milestone

**Release twice per trained model.** After training, publish the model and mark its evaluation pending. Evaluate the starting and final checkpoints with search first. Then run the direct-play panel on the same checkpoints, plus the saved first block for A–F. Publish the match records, scores and updated analysis. Record 120 release milestones for the first 60 runs and 240 for the final 120. Keep preflight and pilot releases separate. Check that the required release is current before starting each new run.

**Track remote evidence.** Record the run ID, source commit, configuration hash, data and model checksums, merged pull request, [Hub revisions](https://huggingface.co/docs/huggingface_hub/en/guides/upload) and deployed Pages revision. Verify each remote file and retry interrupted transfers from the last confirmed step. Never retrain to recover an upload.

**Keep model exports complete.** The [public Hugging Face collection](https://huggingface.co/collections/BurnyCoder/learning-go-through-self-play-and-mcts-with-qwen-6b302d537f2cb348ec982765) lists both original Qwen checkpoints. Add each study model to this collection and make its underlying repository public. Label starting weights and trained outputs separately. Use paths by configuration and seed. Save the base revision, tokenizer, prompt, action map, heads, adapters or full weights, settings and example outputs. [PEFT checkpoints omit the base model](https://huggingface.co/docs/peft/developer_guides/checkpoint), so retain the exact random backbone where needed. Reload each exported model on fixed positions and compare logits, values and chosen moves.

**One source for results.** Propose `uv run go-study report` as the command to rebuild all counts, tables and figures from frozen settings and raw records. Test that independently recomputed game outcomes and summary totals agree. Use explicit pending fields until real scores exist. Record actual costs and resource use separately from estimates. Verify that no sample, example or development score appears as a study result.

| Destination | What readers should see |
| --- | --- |
| README and `docs/` | Plain-language introduction, run table, side-by-side results, architecture and data-flow diagrams, concrete moves, examples, screenshots, setup, replication steps, glossary and next steps. |
| `reports/` | Plan, preregistration, progress, run matrix, reviews and `summary.md`. Keep `experiments/experiments.md`, `experiments/learnings.md` and the matching per-experiment files current. |
| `reports/paper.pdf` | Dated ML paper by Libor “Burny” Burian, Hypercurious Lab, burian.lib@gmail.com. Include methods, evidence, uncertainty, limitations, negative results, appendices and the requested AI disclosure at the end of the paper only. |
| Public GitHub Pages | Interactive game replay and comparisons, losses, outcomes, uncertainty and compute. Link compact published records to full permitted data. Include a conference poster, shareable diagram and animated examples. |
| Live local dashboard | Current prompts, outputs, board, search and training traces, progress, errors and resource use. Distinguish demonstrations, pilot data and completed study runs. |

**Verify public access.** Check the GitHub repository, Pages site, Hugging Face collection, model files and published results while signed out. Keep credentials, private paths, raw local logs and recovery state outside public bundles. Check an allowlist with a dummy secret. Review model and data licenses. Publish permitted raw results through linked Hub storage and keep the interactive site within [GitHub Pages limits](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits).

**Independent review.** Recalculate selected outcomes from move records and compare code with cited algorithms. Inspect leakage, score aggregation, reward shortcuts, early passes, symmetry, seed pairing, compute fairness, uncertainty and missing data. Compare the paper, README, reports, model cards and live pages with the same results. Preserve evidence and record any corrections in `reports/reviews/`. Repeat the review after each experiment stage, fixing and retesting any material defect.

**Completion.** A clean checkout can restore the environment, load a published player, replay a match and regenerate the reported numbers. All 180 jobs and 360 study releases reconcile with the run matrix. A reader can see whether the primary claim held, which controls changed the conclusion and where the evidence remains uncertain. A well-supported negative finding is a valid result.

**Language experiment · 27 December.** The [new execution order](runs.md#one-reason-and-one-move) inserts an independent recommendation probe, followed by search-guided self-play reinforcement learning in which Qwen produces a public reason and **one** move per actual turn. The ordinary A player generates no tokens. A fresh Go policy head and value head produce scores from the released decoder before learning starts. Compare the exact initial and trained player in every variant.

**Natural explanations.** After [the capped run](experiments/dev-language-post-L-02/experiment.md), [greedy generation](experiments/dev-language-post-L-eos-02/experiment.md) without a length limit repeated invalid point descriptions during search. Start afresh under [Qwen’s own text settings](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/README.md), also without a length limit. Preserve both failed attempts. Then apply the [same test and comparison sequence](language-protocol.md).
