# How to check the reinforcement learning updates

## Independent scientific review

The [evidence audit](../reports/reviews/evidence-audit.md) and [earlier review](../reports/reviews/independent-audit.md) separate the untested registered endpoint from the development matches. Use the [locked setup](reproduce.md#local-setup). In PowerShell, run these checks with the numerical [run archives](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/tree/main/runs) in `results/local/RUN_ID/`.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:JAX_PLATFORMS = 'cpu'
uv run --no-sync go-study plan
uv run --no-sync go-study fetch --tokenizers-only
uv run --no-sync python -m go_study.check_archived_matches
uv run --no-sync python -m go_study.check_language_evidence
uv run --no-sync python -m go_study.independent_statistics
uv run --no-sync go-study verify-updates dev-timing9-post-A-01
uv run --no-sync go-study verify-updates dev-pilot-post-A-02
uv run --no-sync go-study verify-updates dev-control-base-A-03
uv run --no-sync go-study verify-matches dev-pilot-post-A-02
uv run --no-sync go-study head-to-head
uv run --no-sync go-study challenge base
uv run --no-sync go-study verify-recovery
uv run --no-sync go-study fit-check
```

The [exhaustive referee comparison](../reports/reviews/independent-go-search.md) also needs the local first block of the unfinished language run. With all inputs available, `uv run --no-sync python tests/test_independent_go.py --record` refreshes its [counts and source hashes](../results/checks/independent-go.json). The [CPU prediction check](../reports/reviews/independent-readout.md) requires the original local adapters. The [architecture review](../reports/reviews/independent-architecture.md) distinguishes checks on published data from checks on local logs.

The [match recount](../reports/reviews/archived-matches.md) checks signed outcomes, opponent assignments, opening sensitivity and exact prompt overlap. The [language check](../reports/reviews/language-evidence.md) distinguishes the public summary from checks that require the maintainer’s retained files. With those files present, add `--local` to the language check and run `uv run --no-sync python -m go_study.independent_loss`. Neither command starts an actor. The [historical CPU prediction differences](../results/checks/cpu-readout.json) are **Unverified** in the current audit. The saved comparison lacks full CPU prediction vectors.

To rebuild the reports, figures, site data and manuscript from committed evidence, run `uv run --no-sync go-study report --screenshots` with the [browser installed](reproduce.md#local-setup). This command does not train a model or generate new predictions. Keep the CPU environment variables set for tests and rendering.

## Training objective

The player generates its own games, uses search to improve the move distribution, learns from the result and plays again with the updated parameters. A change in the weights verifies that learning code ran. A gain in [paired matches](../reports/preregistration.md#matches-and-leakage) is a separate empirical question.

## Primary language player

For the [conditional pass experiment](../reports/terminal-protocol.md), use `--terminal` with `az verify`. The [first-block replay](../src/go_study/az_shared.py) checks a byte-for-byte shared game file plus a digest of every ordered root and leaf response in the first block. The ordinary probability release supplies both reference digests. The public verifier also requires the primary match to have triggered the experiment. The second actor plays fresh games. The [loss audit](../src/go_study/audit.py) obtains the corrected policy from integer visits and independently scored pass continuations. Raw game targets are the unmodified visit fractions. [Check the planned selection](reproduce.md#conditional-training-with-proven-pass-outcomes) without an optimizer or a GPU.

After a release, check out its GitHub revision and use the [local setup](reproduce.md#local-setup). Run the first command for the probability player or the second for the written-score player after its own release. These commands do not start a match or train a model.

```powershell
uv run --no-sync go-study az verify --public
uv run --no-sync go-study az verify --public --digits
```

The [public verification path](../src/go_study/az_public.py) uses [anonymous Hub downloads](https://huggingface.co/docs/huggingface_hub/en/package_reference/file_download#huggingface_hub.snapshot_download) with explicit file lists. It retrieves the pinned post-trained tokenizer and its template, the [dataset](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/tree/main/runs) files for one run and its three [adapter exports](https://huggingface.co/collections/BurnyCoder/learning-go-through-self-play-and-mcts-with-qwen-6b302d537f2cb348ec982765). Each public release has a committed file manifest under `results/language`. The script checks the file digests and reports the resolved Hub commits. If the checkout predates the corresponding release it stops without downloading. A newer Hub revision with different bytes cannot substitute for the files named by this checkout.

[The verifier](../src/go_study/az_run.py) replays each game, checks legality and scores using an independent implementation, checks the policy and value readouts, and recomputes policy and value losses on CPU. It [reconstructs the search trees](../src/go_study/az_trace.py) from archived root and leaf predictions, using [a second implementation](../src/go_study/az_reference.py) to check visit counts, signed returns and final moves. It also checks any completed evaluation. It does not generate any of those predictions anew, compute gradients or reproduce optimizer steps. [Verification scope](../reports/reviews/52-public-weights.md).

For an offline check of just the games, searches and loss calculations, install the pinned tokenizer first and point `uv run --no-sync go-study az verify --folder path/to/dev-language-post-L-plain-02` at the folder containing `config.json`. Use the other run folder with `--digits` for the numeric version. This mode checks the recorded adapter statistics for consistency with the release. Only `--public` additionally fetches the tensors and recomputes the changes.

## Verify the losses on a CPU

Use the [local setup](reproduce.md#local-setup). Pick a released ID from the [experiment index](../reports/experiments/experiments.md). This [verified example](../results/checks/public-timing.json) uses the first timing release. The command retrieves public data only. It never loads an optimizer or a language model.

```powershell
$run = 'dev-timing9-post-A-01'
uv run --no-sync hf download BurnyCoder/qwen-go-selfplay --repo-type dataset --include "runs/$run/*" --local-dir .runtime/public
uv run --no-sync go-study verify-updates $run --folder ".runtime/public/runs/$run"
```

The frozen record in `results/runs/RUN_ID.json` contains the file digests, training statistics and maximum observed reconstruction errors. The verifier checks the compressed trajectory, selected IDs and per-update trace against these digests. A changed prompt, repeated position, out-of-order step or mismatched loss fails the check. The [test cases](../tests/test_audit.py) include label sign errors, illegal logits, interrupted updates and changes to a frozen parameter.

## Verify the development restart

The [restart analysis](../reports/reviews/08-recovery.md) records the affected pilot and both process revisions. The [compact comparison](../results/checks/pilot-recovery.json) is available during training. After the pilot training release, download its run folder and check the two traces on a CPU.

```powershell
$run = (Get-Content -Raw results/checks/pilot-recovery.json | ConvertFrom-Json).run_id
uv run --no-sync hf download BurnyCoder/qwen-go-selfplay --repo-type dataset --include "runs/$run/*" --local-dir .runtime/public
uv run --no-sync go-study verify-updates $run --folder ".runtime/public/runs/$run"
uv run --no-sync go-study verify-recovery --folder ".runtime/public/runs/$run"
```

The first check consumes only committed updates. The second matches the discarded trace to the same steps in that retained trajectory. It replays legal positions and reconstructs training losses on each side before comparing outputs. The [audit code](../src/go_study/recovery.py) checks the source hashes, ordered prompts and exact paired statistics. Keep `discarded-updates.jsonl.zst` separate from `updates.jsonl.zst`. Adding both files together would overstate the volume of training and count positions twice. Neither file contains optimizer state.

## What is compared

The [trainer](../src/go_study/model.py) accumulates gradients in smaller batches. The [independent replay](../src/go_study/audit.py) reconstructs each effective batch from the [game record](../src/go_study/rollout.py) and the [rules](../src/go_study/go.py). Each compressed line in `updates.jsonl.zst` contains the step number, ordered game and move IDs, complete board prompts, unmasked action logits and scalar values actually used for that update. If a checkpoint rolls back after a crash, the trace keeps the replacement steps. All local attempts remain logged.

For each selected position $i$, let $A_i$ be the legal moves, $l_{ia}$ the action logits, $v_i$ the predicted value and $w_i$ the outcome for Black. Plies $t_i$ start at zero. The outcome from the current player's perspective is $z_i=(-1)^{t_i}w_i$. In standard self-play the policy target is the fraction of root traversals assigned to each action,

$$
\pi_{ia}=\frac{N_{ia}}{\sum_{b\in A_i}N_{ib}}.
$$

The auditor derives this distribution directly from the counts. The Gumbel, relabeling and imitation conditions instead use their [specified targets](../reports/preregistration.md#learning-and-search). For each batch of $m$ positions the two terms in the [AlphaZero objective](https://arxiv.org/pdf/1712.01815#page=3) are

$$
L_{\pi}=-\frac1m\sum_i\sum_{a\in A_i}\pi_{ia}\log\frac{\exp(l_{ia})}{\sum_{b\in A_i}\exp(l_{ib})},
\qquad L_v=\frac1m\sum_i(v_i-z_i)^2.
$$

The sum is the logged data loss. Weight decay is applied separately by [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html). The audit uses [SciPy log-softmax](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_softmax.html) in float64 and [math.isclose](https://docs.python.org/3/library/math.html#math.isclose) for all three quantities. The absolute tolerance of $3\times10^{-5}$ and relative tolerance of $2\times10^{-6}$ allow for rounding in float32 reductions and gradient accumulation. These are engineering tolerances. The per-step outputs make tighter rechecks possible.

## Replay a search without loading Qwen

After downloading the run as above, verify its [search record](../results/search) with the same CPU environment.

```powershell
uv run --no-sync go-study root-visits $run --folder ".runtime/public/runs/$run"
```

This is a read-only comparison. For standard PUCT self-play, [the first traversal check](../src/go_study/root_visits.py) reconstructs the legal moves, the seeded Dirichlet draw, the initial edge and the resulting one-visit training target. It checks which played moves had alternatives, how often the full search produced exactly the same policy target and which training examples were actually selected. It excludes expert blocks. Gumbel AlphaZero has a different target and is outside this calculation.

For post-trained A development runs with an [opening replay](../src/go_study/opening_search.py), each line of `opening-search.jsonl.zst` identifies one block, parallel group and zero-based ply. Each frame in that line contains the ordered prompts, unmasked logits and scalar values for a batched actor call. The replay compares each input prompt, verifies the full-budget decision and checks the first two root selections with shorter searches. Finally it removes only the value contribution to selection at the second traversal. The alternative action requires no new child prediction because the intervention ends before following that edge. The [dated exploratory analysis](../reports/reviews/05-search-diagnostics.md) describes the exact question, formula, control and limitations.

## Verify match summaries separately

The [match auditor](../src/go_study/evaluation.py) replays each saved history and checks the reported margin and points. It checks every decision's role and seed, the legal root mask, the selected move and the simulation budget. It recomputes the moves of the deterministic and seeded heuristic opponents. For classical search it checks the saved root visit counts and legality without rerunning all rollouts. For KataGo it compares the stored query with the full history and decodes the final answer again. This verifies consistency with the recorded engine output. It does not make the external engine deterministic.

The [release step](../src/go_study/evidence.py) reconstructs all panel scores, initial-to-final changes, threshold crossings and the analysis excluding overlapping opening families. All scheduled games stay in the primary calculation. The [adversarial test](../tests/test_audit_matches.py) mutates an otherwise valid match archive and a saved summary separately. A scripted passing opponent is allowed only in the explicitly labeled rehearsal, which is barred from research releases.

## Check the published comparisons

The [report builder](../src/go_study/reports.py) checks the identity of each evaluation, the number of openings, opponent and color totals, match points, panel weights and unrounded threshold flags. It performs those checks for both the original and restricted panels before writing the [paired report](../reports/comparisons.md). Rebuilding from a compact table can expose inconsistent numbers, but cannot identify a coherently modified game record. The raw replay checks above serve that purpose.

The [paired tests](../tests/test_contrasts.py) compare the resampling calculation to [SciPy's paired percentile bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html). They include artificial cases where a player starts ahead, finishes further ahead, and gains an amount different from either absolute gap. Every interval uses the same seed index for both arms in a resampled pair. No individual game acts as an independent training replicate.

## Did the language model change?

At release the auditor compares the [safetensors](https://huggingface.co/docs/safetensors/index) exports from initialization, the first block when saved, and the final block. It counts changed entries for each parameter group. For [LoRA](https://arxiv.org/pdf/2106.09685v2#page=4), a low-rank adapter adds $(\alpha/r)BA$ to a frozen linear layer. The auditor also compares those products and reports the number of changed modules. The Euclidean norm of the concatenated differences equals the square root of the sum of squared Frobenius norms over all matrices. Frozen entries present in both files must match exactly. For checkpoints omitting the frozen weights, the pinned source revision, weight-loading checks and list of optimizer parameters are the relevant evidence.

These checks do not prove that the action targets are optimal, that the gradient direction improves playing strength or that an observed improvement will generalize. The [predeclared hypothesis](../reports/preregistration.md) depends on the matched evaluation and replication across independent training seeds.

## Outcome predictions and second passes

The [pilot comparison](../reports/reviews/10-development-values.md) uses all saved self-play games in each completed block, including positions outside the optimizer sample. It uses pre-update values and the actual final results. The [checker](../src/go_study/value_check.py) also scores the first opportunity for either color to end the game with an immediate win. Replaying a different final move does not update the model or the match scores.

The maintainer can run `uv run --no-sync go-study pilot-values` after any completed block and again before freezing the trained pilot, followed by `uv run --no-sync go-study pilot-draws` for the same prefix. It checks the retained prefix before adding later blocks. `uv run --no-sync go-study report --screenshots` rebuilds the [comparison](../reports/experiments/dev-pilot-post-A-02/values.md), diagrams and paper from the compact evidence. The [public pilot folder](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/tree/main/runs/dev-pilot-post-A-02) contains the completed game files, timing records, configuration and selection lists that accompany this comparison. The active block stays local. Download the matching release into a fresh directory to check the published prefix. Check out the commit linked from that release's dataset card if you are reproducing an earlier analysis.

```powershell
$run = (Get-Content -Raw results/checks/pilot-values.json | ConvertFrom-Json).run_id
uv run --no-sync hf download BurnyCoder/qwen-go-selfplay --repo-type dataset --include "runs/$run/*" --local-dir .runtime/public
uv run --no-sync go-study pilot-values --folder ".runtime/public/runs/$run"
```

## Drawn games

Use the same downloaded pilot folder as above. Run `uv run --no-sync go-study pilot-draws --folder ".runtime/public/runs/$run"`. This independently checks the [score identity and prediction](../reports/reviews/14-drawn-games.md) against the final boards, a second scoring implementation and the sampled position identifiers. The first public [prediction](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/pull/45) separates the already visible games from later blocks of the same pilot. The command checks files and prints results without running a model.

### Check the game video

Run `uv run --no-sync pytest -q tests/test_draw_video.py` with [FFmpeg installed](reproduce.md#local-setup). The [video test](../tests/test_draw_video.py) decodes the released [WebM](assets/draw.webm) and compares the color at every intersection in every frame with a separate [sgfmill](https://mjw.woodcraft.me.uk/sgfmill/doc/1.1.1/boards.html) replay. It checks the marker for each placement, the sequence of passes, the final hold and a separately rendered stream. This catches a wrong board orientation or a dropped pass even when the [summary counts](../results/checks/pilot-draws.json) are correct. It cannot verify the model's original logits.

[Playback checks](../tests/test_dashboard.py) include a jump to the last second. The local server initially sent the whole file even when the browser requested bytes. The browser could play it but could not seek. The [server tests](../tests/test_monitor.py) now check [partial responses](https://www.rfc-editor.org/rfc/rfc9110.html#section-14.1.2) on the video separately from full responses for JSON and HTML. See the [complete test record](../results/checks/video-tests.json).

## Repeated network predictions

The [actor replay](../reports/reviews/13-batch-timing.md) compares repeated board prompts within a fixed training block. It reconstructs searches with the original inputs and scores. With the [pilot folder](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/tree/main/runs/dev-pilot-post-A-02) including `actor-batches.jsonl.zst`, run `uv run --no-sync go-study pilot-batches --folder $pilot`. A prediction can come from a node deep in the tree. A different best legal move at that node does not establish a different self-play move.

## Time and resource estimates

The [operating history](../reports/progress.md#operating-history) gives timestamped samples. GPU load, video memory, processor load and system RAM include activity outside the worker. A percentage is a sample at that moment. The peaks in each experiment report are maxima over the sampled process interval. Interruptions can split a run into several intervals. The [meter](../src/go_study/records.py) estimates whole-device GPU energy using sampled power. It excludes CPU and other system energy. See the [NeurIPS compute reporting guidance](https://neurips.cc/public/guides/PaperChecklist).

The [training projection](../src/go_study/reports.py) multiplies the mean measured duration of a complete training schedule by the number of untrained assignments. It excludes the short controls. The separate [match estimate](../src/go_study/progress.py) uses the first complete development pilot as a fixed reference once its evaluation is verified. For each [unevaluated study assignment](../protocol/jobs.csv) count both endpoint panels in both modes. For assignments with an additional first-block panel, add the average of the pilot's two direct-play times against the primary opponents. Each [batch timer](../src/go_study/evaluation.py) includes moves by both sides and game verification. It excludes loading Qwen, the opening overlap check, writing the merged archive and publishing the result.

At constant batch duration, multiply the pilot time for a setting and checkpoint by the number of study batches required for that setting. At constant time per game, multiply instead by the ratio of study games to pilot games. The [parallelism limit](../src/go_study/study_lock.py) is common to both. Neither assumption is guaranteed. Larger batches change inference throughput and the chance of waiting for a long game. See [NVIDIA's discussion of throughput and latency](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html). Qwen runs in PyTorch here. Both scenarios assume one device running continuously. They exclude teacher preparation, downtime and uncompleted development work, and do not credit partial runs. They are conditional estimates with no probability attached.

## Head-to-head

The [supplementary comparison](../reports/reviews/16-head-to-head.md) uses the post-trained pilot before and after the full schedule. The [runner](../src/go_study/head_to_head.py) reads both published files into two separate players, verifies their identities and uses the same [match loop](../src/go_study/evaluation.py) on both sides. Each mode receives the same paired openings. Every game is saved with both players' moves, legal sets, policies, values, seeds and visit counts. The learner is labeled `player` and the opponent `start`. A hit on the maximum is checked even when several moves tie. [Scores](../src/go_study/duel_report.py) use the trained player's perspective.

After publication, verify the supplementary raw archive and the training-overlap check from the same revision as this checkout. The command needs the recorded pilot games. No model or optimizer runs.

```powershell
$run = 'dev-pilot-post-A-02'
uv run --no-sync hf download BurnyCoder/qwen-go-selfplay --repo-type dataset --include "runs/$run/*" --local-dir .runtime/head
uv run --no-sync go-study head-to-head --folder ".runtime/head/runs/$run"
```

To generate or resume the separate check on the original training machine after the evaluated release, use `uv run --no-sync go-study head-to-head --play`. To pause safely, use `uv run --no-sync go-study pause dev-pair-post-A-02`. After completion, `go-study head-to-head` defaults to local read-only verification and cannot overwrite the comparison. The raw archive belongs to the source pilot. No supplementary game counts toward the [registered endpoints](../reports/preregistration.md).

## Follow-up games

[Planned pairs and order](../reports/runs.md#head-to-head-priority) · [Decision and holdout](../reports/reviews/17-recovery-matches.md) · [Selection and replay](../src/go_study/challenges.py). These comparisons use the [same two-player match loop](../src/go_study/head_to_head.py) as the original head-to-head check. Every trained player faces **its own** untrained Go initialization, including the identical language release. Only the trained weights change within a comparison. Scores in the follow-up table always belong to that trained checkpoint.

After a result is published, run this from a checkout of the matching public revision. The example uses Base. The export directory contains the game records used to check training overlap in addition to the match archive. The verifier only reads data.

```powershell
$run = "dev-control-base-A-03"
hf download BurnyCoder/qwen-go-selfplay --repo-type dataset --include "runs/$run/*" --local-dir .runtime/head
uv run --no-sync go-study challenge base --folder ".runtime/head/runs/$run"
```

For the post-trained pilot substitute `dev-pilot-post-A-02` for the source directory and use `post-first` or `post-final`. Only training data seen through the selected export count toward leakage. A reserved replication appends `-repeat` to its qualifying key. Each [comparison record](../results/study.json) includes the export hashes, complete moves, opening families, scores, samples of device use and the hash of the raw game file. Each game record includes both players' actual decisions. An opening or checkpoint substitution fails verification. Public game replays check saved moves and budgets. They cannot recompute hidden state activations from saved decisions.

On the training machine after verified publication of the model, `uv run --no-sync go-study challenge base --play` plays or resumes the next allowed comparison. For a safe pause use `uv run --no-sync go-study pause dev-match-base`. Substitute the corresponding key for later cases. The evidence lives in `results/challenges/dev-match-KEY.json`, the raw archive in the source run's folder. Run `uv run --no-sync go-study status` followed by `uv run --no-sync go-study report --screenshots`, review the results and publish the source player again under its existing release stage. Each completed comparison has its own report, figure and game archive. Keep the ordinary fixed-opponent evaluation independent.

## Paired matches

The [match review](../reports/reviews/12-paired-examples.md) fixes the example by schedule. The [paired verifier](../src/go_study/paired_play.py) recomputes the signed results, official scores and opening comparisons from the [evaluation archive](../src/go_study/evidence.py). For every evaluated run it reconstructs [passes and game lengths](../reports/reviews/15-early-passes.md) after the assigned opening. It checks which moves had alternatives, with separate totals by color and opponent. Its extra terminal replay covers only the main post-trained development pilot. It scores the first winning second pass for the learner. A win already taken, a win delayed and a game without such a choice all add zero points. The resulting hypothetical totals have no role in the registered test.

After an evaluated release, the following commands select the most recent evaluated player and check its public records on CPU. Use an empty target directory and the revision matching your checkout when reproducing an older release.

```powershell
$study = Get-Content -Raw results/study.json | ConvertFrom-Json
$run = ($study.runs | Where-Object { $_.evaluation } | Select-Object -Last 1).id
if (-not $run) { throw "No evaluated release in this checkout" }
uv run --no-sync hf download BurnyCoder/qwen-go-selfplay --repo-type dataset --include "runs/$run/*" --local-dir .runtime/matches
uv run --no-sync go-study verify-matches $run --folder ".runtime/matches/runs/$run"
```

The verification matches model export digests in the match identity to the public reload record. It checks every game against its planned color, opening, opponent and seed. [Opponent checks](../src/go_study/evaluation.py) recompute the simple bots, validate the classical UCT visit budget and chosen maximum, and reparse recorded KataGo requests and responses with the pinned evaluation identity. The verifier checks played actions against saved probabilities and visits. It does not rerun Qwen, the UCT rollouts or KataGo, and it cannot establish that the logs represent unique optimal moves. The [methods review](../reports/standardized-methods-review.md) explains how histories affect positional superko and legal moves.

## Fixed-batch diagnostic

The [development protocol](../reports/reviews/07-fixed-batch.md) selects the first eligible observation for each combination of color and signed outcome in the post-trained pilot's initial training permutation. This exercises the real adapter and both heads on visit targets from self-play. It deliberately reuses examples. It has no evaluation matches, does not alter the pilot's final weights and never enters a registered score.

The [worker](../src/go_study/fit_run.py) requires a verified evaluation release and a review. It restores the initial player and starts a fresh optimizer. To run it as the study maintainer, use `uv run --no-sync go-study fit-check --train`. This same command continues a paused diagnostic. Its logs contain the complete prompts and outputs. Its checkpoint lives in a separate run folder and its final export is named `fixed.safetensors`. Publish it with the original pilot's evaluated release after rebuilding the reports.

After the diagnostic is released, use the public data to verify it on a CPU.

```powershell
$run = (Get-Content -Raw results/checks/fixed-batch.json | ConvertFrom-Json).source_run
uv run --no-sync hf download BurnyCoder/qwen-go-selfplay --repo-type dataset --include "runs/$run/*" --local-dir .runtime/public
uv run --no-sync go-study fit-check --folder ".runtime/public/runs/$run"
```

The [verifier](../src/go_study/fit_check.py) derives the boards again, checks each training loss and compares the fixed endpoint with predictions after reloading the saved weights. It computes the natural-log excess over target entropy, called the KL divergence from search to the fitted policy. [SciPy log-softmax](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_softmax.html) computes log probabilities directly and [xlogy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.xlogy.html) handles zero target probabilities. Move examples use the [first maximum](https://numpy.org/doc/stable/reference/generated/numpy.argmax.html) among legal actions. The criterion requires every position to pass. The [original specification](../reports/reviews/07-fixed-batch.md#decision-and-limits) defines the limits and the required initial gradients. To try the separately released weights on CUDA, use `uv run --no-sync go-study play $run --checkpoint fixed`.

## Passes in training

Download the development pilot directory as in the [fixed-batch check](#fixed-batch-diagnostic), then run the CPU replay on the selected example lists and their complete source games.

```powershell
$run = (Get-Content -Raw results/checks/training-passes.json | ConvertFrom-Json).run_id
uv run --no-sync go-study training-passes --folder ".runtime/public/runs/$run"
```

This checks the [recorded measurements](../results/checks/training-passes.json) without modifying them. A maintainer can omit `--folder` to rebuild the measurements from the local raw files. Run `uv run --no-sync go-study report` to render the [table](../reports/experiments/dev-pilot-post-A-02/training-passes.md).

## Decisions

The [two examples](../reports/experiments/dev-pilot-post-A-02/decisions.md) trace actual search decisions. [Selection procedure](../reports/reviews/22-decisions.md) · [Recorded choices](../results/checks/decisions.json). To check them on CPU, download only the corresponding self-play block.

```powershell
$run = (Get-Content -Raw results/checks/decisions.json | ConvertFrom-Json).run_id
uv run --no-sync hf download BurnyCoder/qwen-go-selfplay --repo-type dataset --include "runs/$run/blocks/02.jsonl.zst" --local-dir .runtime/public
uv run --no-sync go-study decisions --folder ".runtime/public/runs/$run"
```

The verifier checks the game archive digest, repeats the stated selection, reconstructs the noisy root prior, checks visit counts, and scores both the real game and the alternative pass. It makes no new model calls. Maintainers can run `go-study decisions` without a directory to recreate the checked-in evidence from local raw data. The ordinary `go-study report` command renders all examples.

## Black on the same board

The [first decision check](../reports/reviews/23-openings.md) uses the [two players' actual scores](../reports/experiments/head-to-head/experiment.md#black-on-the-same-board) before either can change the opening. The command below uses the original post-trained match archive. For a follow-up, download the named archive from the corresponding experiment page and use its `dev-match-…` identifier and source run directory.

```powershell
$run = "dev-pilot-post-A-02"
uv run --no-sync hf download BurnyCoder/qwen-go-selfplay --repo-type dataset --include "runs/$run/head-to-head.jsonl.zst" --local-dir .runtime/public
uv run --no-sync go-study first-moves dev-pair-post-A-02 --folder ".runtime/public/runs/$run"
```

Passing `--folder` verifies all [recorded policy and value vectors](../results/first-moves/dev-pair-post-A-02.json) on CPU. With the full local archive, omit `--folder` to regenerate the record before `go-study report`.

## Matched search training

These checks apply only if the [Gumbel comparison](../reports/runs.md#conditional-gumbel-training) runs. Use [the same two search algorithms](../reports/standardized-methods-review.md#gumbel-comparison-and-unvisited-moves) in reproduction. The [Gumbel verifier](../src/go_study/gumbel_audit.py) reconstructs the distinct candidates, final recommendation and policy target. The check on loss uses these targets and each player's signed terminal result. The ordinary PUCT verifier uses visit fractions.

For a **released** comparison, use either pair of IDs from the [review](../reports/reviews/24-gumbel-training.md). This example downloads the post-trained pair. All games for the new player and the parent control's first training block suffice.

```powershell
$g = "dev-search-post-G-02"
$a = "dev-pilot-post-A-02"
uv run --no-sync hf download BurnyCoder/qwen-go-selfplay --repo-type dataset --include "runs/$g/*" "runs/$a/blocks/01.jsonl.zst" --local-dir .runtime/public
uv run --no-sync go-study verify-updates $g --folder ".runtime/public/runs/$g"
uv run --no-sync go-study compare-search $g --folder .runtime/public/runs
```

The comparison checks the same starting export hash, source model, tokenizer IDs, settings and both game files. It counts different moves visited on the first turn of each complete game. The two conditions may finish different numbers of games before reaching the training volume. Each opening contributes once. Use [follow-up games](#follow-up-games) separately to evaluate playing strength.

## Earlier boards and repetition

The [history test](../reports/reviews/25-chess-history.md) compares two actual histories with identical inputs. To measure how often deleting earlier boards could have changed the legal actions during the first two training experiments, run the following against the published games. This uses the CPU and leaves the public counts untouched.

```powershell
foreach ($id in @("dev-pilot-post-A-02", "dev-control-base-A-03")) {
    uv run --no-sync hf download BurnyCoder/qwen-go-selfplay --repo-type dataset --include "runs/$id/blocks/*.jsonl.zst" --local-dir .runtime/public
    uv run --no-sync go-study history-masks $id --folder ".runtime/public/runs/$id"
}
uv run --no-sync python -m pytest -q tests/test_search_history.py
```

Read `affected` as the number of decisions where the legal set would expand, and `actions` as the total number of extra placements at those decisions. Running `history-masks` without `--folder` regenerates the record from the corresponding local games.

## Captures in checkpoint games

The `first-moves` command for any published match also verifies the [capture examples](../reports/reviews/26-captures.md). It checks the archive hash, recovers the full policy, visit and value vectors for the selected moves and determines all affected stones through legal replay. Running [the report](../src/go_study/reports.py) reconstructs the opportunity counts by player and mode. Follow [the original download procedure](#black-on-the-same-board) and [the new comparisons](#follow-up-games). In the [viewer](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#captureReplay), switch between the played move and a hypothetical capture in a loss. The game result always belongs to the played move sequence.

## Language probe

Run `uv run --no-sync go-study language` with the [pinned post-trained tokenizer](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) in the shared cache and the released answers in `results/checks/language.json`. The [checker](../src/go_study/language_probe.py) reconstructs each board, the legal list, the prompt and the text from token IDs. It verifies all adapter hashes and replays each legal suggestion. It does not infer a cause for any past decision. The [protocol](../reports/reviews/27-language-probe.md) specifies how we chose the examples.

The original study operator records the answers once using `uv run --no-sync go-study language --generate`. This requires the evaluated pilot release receipt and its three weight exports. It refuses to overwrite a recorded result. The isolated journal is under `logs/language/`. The raw prompt, public text, exact tokens and outcome check are retained in the results file.
