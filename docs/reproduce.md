# Reproducing the Go study

[Research design](../reports/preregistration.md) · [Study settings](../protocol/study.toml) · [Job register](../protocol/jobs.csv) · [Run order](../reports/amendments.md)

The [current primary player](../reports/language-protocol.md) generates an English reason and uses Qwen tokens for policy and value. The earlier reference player is post-trained Qwen3.5-0.8B with two new Go heads. Reinforcement learning uses 16-simulation Monte Carlo tree search for both colors in every self-play game. A complete game provides all rewards. In the language experiments, both Qwen checkpoints use search throughout evaluation. Only the earlier comparison matrix includes a second test with search disabled. Base starts independently from its own published weights. After each language release, [one CPU command](audit.md#primary-language-player) retrieves the public data and adapters for verification.

## Primary language player

The [earlier run](../reports/experiments/dev-language-post-L-02/experiment.md) had a token cutoff and was stopped. Use the fresh run below. Both token interfaces generate until Qwen ends each explanation. A slow or repeating response can hold up the whole batch. Watch the live transcript. An interrupted or out-of-context answer is never silently turned into a training label.

Use the setup below, including the pinned post-trained tokenizer and weights, and the publication procedure for each stage. The release guard in [phases.py](../src/go_study/phases.py) checks for a clean, published checkout, a local release receipt and the previous pilot. A fresh clone can verify public games on CPU without those receipts. Reproducing the production training sequence under another account requires changing the repository, dataset and collection in the configuration and rebuilding the prerequisite releases.

For the separate [decoder timing and equivalence check](../reports/reviews/35-decode-acceleration.md), run `uv run --no-sync python -m go_study.decode_check` on a published revision. It uses saved inputs only. Each revision has its own output under `results/local/language-decode`. This check is separate from the numbered Go experiments. After a restart a [local store](../src/go_study/decode_recovery.py) recovers completed text only when the prompt, training seed, configuration and exact adapter match. Recovery is separate for self-play and evaluation. Partial answers restart. The independent model reload probe must generate its own replies.

1. Start the local monitor as described below, then run `uv run --no-sync go-study az train`. Every turn for both colors includes search. For a controlled pause run `uv run --no-sync go-study pause dev-language-post-L-plain-02`. After a stop or reboot use `uv run --no-sync go-study az resume` with the same configuration. The runner saves after each stage and periodically within long games or updates.
2. Run `uv run --no-sync go-study status`, `uv run --no-sync go-study az freeze`, `uv run --no-sync go-study az verify` and `uv run --no-sync go-study report --screenshots`. Inspect the results, commit and merge, then run `uv run --no-sync go-study publish trained dev-language-post-L-plain-02`.
3. Run `uv run --no-sync go-study az evaluate`. Use the same command after interruption. The first opponent is the same player at initialization. A majority of outright wins triggers a fresh comparison. Both exports also face a uniformly random legal player. Repeat the checks in step 2 and publish as `evaluated`.

[Implementation comparison with AlphaZero](../reports/reviews/30-alphazero.md) · [Independent replay](audit.md) · [Settings](../protocol/language.toml)

## Conditional training with proven pass outcomes

If the probability player does not win both scheduled majorities, publish its full evaluation and run this experiment before written scores. Follow the [conditional protocol](../reports/terminal-protocol.md). The [CPU preview](../reports/reviews/57-terminal-implementation.md) can be checked as soon as the primary first block is available.

1. Run `uv run --no-sync go-study az preview --terminal`. With downloaded data, add `--folder PATH` pointing to the probability run folder that contains `blocks/01.jsonl.zst`. This checks the selected examples against [the pre-match record](../results/checks/terminal-projection.json) without generating model outputs.
2. Keep the primary raw run and exported weights in their original locations. After the trigger, run `uv run --no-sync go-study az train --terminal` or `uv run --no-sync go-study az resume --terminal` for recovery. The first collection and the predictions used by its searches are shared. The learner starts from fresh initialization and generates new second-block games.
3. Use the same release procedure as for the probability player with `--terminal` on each `az` command. The experiment ID is `dev-language-post-S-terminal-02`. After the training release, run `uv run --no-sync go-study az evaluate --terminal`. The [public audit](audit.md#primary-language-player) uses `uv run --no-sync go-study az verify --public --terminal`.

## Written move scores and value

Follow the [separate protocol](../reports/numeric-protocol.md) after the primary evaluation and any triggered pass experiment are published. Add `--digits` to each `az` command above. The corresponding commands are `uv run --no-sync go-study az train --digits`, `az resume --digits`, `az freeze --digits`, `az verify --digits` and `az evaluate --digits`, with the same `uv run --no-sync go-study` prefix. Use `dev-language-post-N-digits-02` for the pause, publication and play commands. Publish the training results before starting evaluation. The [review](../reports/reviews/43-numeric-implementation.md) describes the checks performed on both the generated tokens and the search.

For a signed-out CPU audit of either player after release, download its folder from [the public dataset](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/tree/main/runs). Point `az verify --folder` at the directory containing `config.json` and `blocks`, adding `--digits` for the written scores. Use the same repository revision as the release, with the pinned tokenizer available. This recomputes the games, policy and loss checks. The adapter differences recorded in the release require the adapter exports for independent reproduction.

## Local setup

To regenerate the illustrations and run the video tests, put [FFmpeg and ffprobe](https://ffmpeg.org/download.html) on PATH. Check `ffmpeg -h encoder=libvpx-vp9` and `ffprobe -version`. Only the report and its tests use these tools. The [renderer](../src/go_study/draw_video.py) passes original RGB frames to the [VP9 encoder](https://ffmpeg.org/ffmpeg-codecs.html#libvpx). It replays the first draw with no stones removed or empty points awarded from the [checked-in moves](../results/checks/pilot-draws.json). The [text equivalent](../reports/reviews/14-drawn-games.md#example-game-with-both-conditions) gives the moves, passes and score. Playback timing is illustrative. FFmpeg builds can give different compressed bytes.

The execution target is 64-bit Windows with Python 3.12, an NVIDIA GPU with bfloat16 support, an appropriate CUDA driver, [uv](https://docs.astral.sh/uv/getting-started/installation/), Git and a 64-bit GCC with [128-bit integers](https://gcc.gnu.org/onlinedocs/gcc/_005f_005fint128.html). The classical search opponent compiles on first use. Put `g++` on PATH. The Python referee, scripted rehearsal and reanalysis run without model weights. [ReportLab](https://docs.reportlab.com/reportlab/userguide/) builds the paper with fonts shipped in the frozen development environment.

```powershell
git clone https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go.git
Set-Location selfplay-reinforcement-learning-llm-go
Copy-Item .env.example .env
uv sync --frozen --group reference
uv run --no-sync go-study plan
uv run --no-sync go-study fetch --tokenizers-only
uv run --no-sync go-study check --folder .runtime/check
uv run --no-sync go-study replay .runtime/check/results/blocks/01.jsonl.zst
uv run --no-sync python -m pytest -q
```

Edit `.env` before the first download to point to writable local cache, data and log directories. Keep all recovery files and logs out of git. A new `check` folder produces a fresh rehearsal. It plays scripted moves, checks two training blocks with a counter in place of weight updates and exercises evaluation against a passing fixture. These games carry no evidence of model ability. The reference group enables the [Mctx](https://github.com/google-deepmind/mctx) comparison. Use `--no-sync` after the frozen sync to keep that group.

The scripted rehearsal alone can skip the download. The report needs the [pinned tokenizers](../protocol/study.toml) to check saved token IDs, prompts and the chat template. The [setup command](../src/go_study/encoding.py) uses a [Hub file filter](https://huggingface.co/docs/huggingface_hub/guides/download) to populate `GO_HUB_CACHE` without model weights or KataGo. For an offline rebuild, keep this cache, install the video tools and optional browser first, then set `$env:HF_HUB_OFFLINE = '1'` in PowerShell.

## Restore a published player

Use a released ID from the [experiment index](../reports/experiments/experiments.md). The [signed-out reload check](../results/checks/public-timing.json) used the first timing release. On a working NVIDIA installation, run these from the checkout after syncing the environment.

```powershell
uv run --no-sync go-study play dev-timing9-post-A-01
uv run --no-sync go-study play dev-timing9-post-A-01 --moves D4 E4
uv run --no-sync go-study play dev-timing9-post-A-01 --checkpoint start --moves D4 E4
```

The [reader](../src/go_study/public_player.py) downloads the requested [safetensors](https://huggingface.co/docs/safetensors/index) file [without signing in](https://huggingface.co/docs/huggingface_hub/en/package_reference/file_download), checks its SHA-256 against the [frozen evidence](../results/study.json) and fetches the original pinned inputs into the shared cache. The default final player must reproduce three recorded search decisions and all their visit counts. The logits and values use absolute and relative tolerances of `1e-5`. Cross-hardware differences may fail this strict test.

The last JSON line reports the chosen coordinate, the vector of root visits in board order with pass last and the predicted value from the side to play. Supply the entire history, starting with Black, to enforce positional superko. Columns skip I. Row one is at the bottom. Use `pass` for a pass. Two passes finish the game. A nonempty history gets a fresh 16-simulation PUCT search without exploration noise. You can compare `--checkpoint start` and `--checkpoint final`. Use `--checkpoint first` only if an interim export exists. This demonstration adds no observations to the study.

## Inputs and run order

`uv run --no-sync go-study fetch` downloads the two pinned original checkpoints to `GO_HUB_CACHE` and the [pinned KataGo assets](../protocol/engine.toml) to `GO_KATAGO`. It performs no model inference. The experiment uses actual full move histories, [Tromp–Taylor rules](https://tromp.github.io/go.html) and an independent score check with [sgfmill](https://mjw.woodcraft.me.uk/sgfmill/doc/1.1.1/boards.html). The teacher and evaluation networks are separate. On Windows the [engine launcher](../src/go_study/katago.py) adds the actual CUDA and cuDNN library directories from the pinned environment to the child process's [DLL search path](https://learn.microsoft.com/en-us/windows/win32/dlls/dynamic-link-library-search-order). This includes nested architecture directories in CUDA 13 wheels. The [engine settings](../protocol/analysis.cfg) disable symmetry pruning, random symmetries and root noise and retain pre-root history. KataGo search has internal sources of randomness that the [analysis API](https://github.com/lightvector/KataGo/blob/v1.19.0/docs/Analysis_Engine.md) does not seed per query. We retain its responses.

To check the downloaded originals against their exact Hub revisions, use the [Hub checksum command](https://huggingface.co/docs/huggingface_hub/en/package_reference/cli#hf-cache-verify). The [recorded verification](../results/checks/qwen-cache.json) stores only the revisions, file counts and verification times. Repeating it reads the files and contacts the Hub without loading either model.

```powershell
$cache = uv run --no-sync python -c "from go_study.registry import CACHE; print(CACHE)"
$inputs = (Get-Content -Raw results/checks/qwen-cache.json | ConvertFrom-Json).sources
foreach ($model in $inputs) {
    uv run --no-sync hf cache verify $model.id --revision $model.revision --cache-dir $cache --fail-on-missing-files --fail-on-extra-files
    if ($LASTEXITCODE) { throw 'Checkpoint verification failed' }
}
```

The following commands are the study maintainer's sequence. Each new model phase checks a verified public release. Keep model work out of the scripted check. A clean clone contains no maintainer credentials or receipt.

| Command after `uv run --no-sync go-study` | Meaning |
|---|---|
| `pilot time` | Warm up post-trained A with MCTS. Time three groups of 16 games and their updates on 9×9. Repeat on 7×7 only when required. |
| `throughput RUN_ID` | On the selected board's released timing player, verify exact CUDA graph predictions and search against the original execution path. Publish the decision before the main pilot. See [the prospective check](../reports/amendments.md). |
| `pilot main` | After releasing the timing model, train a new post-trained A player on the selected board for 16 blocks. |
| `pause RUN_ID` | Ask the named active worker to save its state and exit at a move, teacher batch or optimizer boundary. Confirm the paused state in the local monitor. |
| `resume RUN_ID` | Continue an interrupted training run from its last verified local snapshot. |
| `evaluate RUN_ID` | After the training release, compare start and finish with search, then direct play. Repeat the command to resume an interrupted evaluation. |
| `fit-check --train` | After publishing and reviewing the evaluated post-trained pilot, run or resume its isolated fixed-batch diagnostic. |
| `fit-check --folder PATH` | Reproduce the [fixed-batch measurements](audit.md#fixed-batch-diagnostic) from the public pilot folder without Qwen. |
| `pilot base-A` | Check one common block starting at the original Base checkpoint. |
| `pilot post-H` | Check the frozen-backbone control on separate development randomness. |
| `pilot post-B` | Check the tied move-token interface with LoRA and a value head. |
| `pilot post-X` | Check memory and optimizer behavior when training the full text decoder and both heads. |
| `lock --check` | Inspect pending development work. Reads only, without inference. |
| `lock` | Create the dated study lock once, after reviews and public releases, before any study data. |
| `train` | With the study lock in place, train only the next unreviewed [assignment](../protocol/jobs.csv). |

A game uses zero-based moves, A1 first, increasing up the board, skipping the letter I. Pass is `size²`. Each compressed `results/local/RUN_ID/blocks/NN.jsonl.zst` contains all complete games from one block. The matching selection file lists sample IDs in optimization order. The trainer checks legality, provenance, signs, scores and policy support before use. `matches.jsonl.zst` holds the separate evaluation games. Use `replay FILE --index 0` to recompute the first score. [Source for game records](../src/go_study/rollout.py) and [match records](../src/go_study/evaluation.py).

## Study lock

The [development table](../reports/runs.md#development-before-the-study-lock) is generated from the same configuration objects and [match schedule](../src/go_study/evaluation.py) used by the worker. Base A runs a full block. Shorter checks exercise the frozen text model, tied vocabulary scores and full text updates. Every development model is trained with search, released, evaluated with search first, released again and reviewed. None of their outcomes enters the registered test.

Run `uv run --no-sync go-study lock --check` to inspect local readiness without starting the GPU worker. A clean clone lacks maintainer release receipts, so it can still show missing local verifications. Before the first registered job, use `uv run --no-sync go-study lock` in a clean checkout after the last development release. It writes `results/lock.json`. Review the file, regenerate the paper and reports, merge the lock and publish the preflight release. The lock command rejects existing study folders to prevent a retrospective freeze. Keep the prior file if a change requires an [amendment](../reports/amendments.md).

The [lock implementation](../src/go_study/study_lock.py) recomputes the timing choice and records the model revisions, update and search settings, sequence of assignments, openings, move codes, KataGo inputs, sample cutoff, execution precision, versioned software and hashes of core source files. It checks which models were evaluated and which weights they used. It never requires a win. The first-block checkpoint is an extra direct condition only for assignments that include it in [the register](../protocol/jobs.csv). Training, recovery and evaluation recheck the experiment specification and the next eligible assignment. The [checks and limits](../reports/reviews/06-study-lock.md) distinguish configuration consistency from numerical reproducibility.

## Local dashboard

Run `uv run --no-sync go-study serve` in a second terminal and visit [the loopback monitor](http://127.0.0.1:8875/). It reads the latest journal every few seconds. Switch between saved and live games, inspect the move probabilities and prompt, and expand the log to see raw model output. In each game the board precedes the marked action. The latest prediction batch can be a deeper search leaf. Its prompt may differ from the displayed root. The [public site](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/) uses only released evidence.

The local status identifies live, paused, verifying, finished and stale records. The last active game can change when a game ends. Positions are counted after a batch of games finishes. The update bar counts completed optimizer steps. Top agreement compares the player's highest-scoring legal move with the largest training target, using the first maximum in case of ties. A score shown during evaluation covers the last completed batch only. Use the paired results after verification for conclusions. [Display logic](study.js) · [Loss calculation](../src/go_study/learning.py) · [Browser tests](../tests/test_dashboard.py).

Open [the published view locally](http://127.0.0.1:8875/?view=published) to see only the saved data. When the live view is open, it reads [the latest local snapshot](../src/go_study/monitor.py) over a loopback connection. Requests run one at a time to avoid [out-of-order responses](https://developer.mozilla.org/en-US/docs/Web/API/Window/setInterval#ensure_that_execution_duration_is_shorter_than_interval_frequency).

To preserve a dated snapshot during a run, use `uv run --no-sync go-study status` followed by `uv run --no-sync go-study report`. The [operating log](../reports/progress.md#operating-history) retains only allowlisted counts and hardware readings. The [three timing groups](../reports/preregistration.md#pilot-and-final-lock) determine whether to keep 9×9 and set the fixed number of positions per block. For duration estimates only, [repeat each observed group](../src/go_study/progress.py) enough times to fill a block, rounding the number of groups up. The time for a single group per block applies only to the initial board decision.

During fixed-volume training, [the monitor](../src/go_study/monitor.py) reports examples actually used by the optimizer separately from positions in completed games. The remaining training estimate uses the mean duration of complete **self-play** blocks in the current process. Multiply that duration by the number of blocks still to finish, then subtract the time since the last block ended. The estimate disappears if the current block already exceeds that mean, the worker stops, or no comparable block has finished. The local view also suppresses stale estimates. Prior sessions, first-block teacher costs and future evaluation or upload time are outside this calculation. Game lengths, the number of discarded positions and competition for the GPU can all change the pace. The estimate is a conditional projection. [Checks of the arithmetic](../tests/test_progress.py) · [Clock calculations](https://docs.python.org/3.12/library/datetime.html#datetime.datetime.fromisoformat).

## Rebuild and publish evidence

`uv run --no-sync go-study report` regenerates the human-readable ledger, comparison tables, figures, animation, [manuscript](../reports/paper.pdf) and static site data. Inputs include the [scripted record](../results/rehearsal.json), [saved checks](../results/checks), [run records](../results/runs), frozen settings and cached tokenizers from [local setup](#local-setup). Install the development group for reporting. No model is loaded.

To include both dashboard figures, install the [Playwright Chromium headless shell](https://playwright.dev/python/docs/browsers) once with `uv run --no-sync playwright install chromium --only-shell`. Then rebuild the complete release with one command.

```powershell
uv run --no-sync go-study report --screenshots
```

The [capture code](../src/go_study/screenshots.py) opens an isolated server in published mode, renders the same saved position on desktop and phone, and checks for access to local telemetry. Browser fonts and rendering can differ between machines. The older [scripted desktop](assets/dashboard.png) and [phone](assets/mobile.png) images stay as preflight evidence.

For the study maintainer, start with `go-study publish preflight` on the merged public branch after GitHub Pages deploys. After each training, run `go-study freeze RUN_ID` to replay and verify, then `go-study report`. Commit and merge the generated files before `go-study publish trained RUN_ID`. Evaluate this released player. Freeze, regenerate and merge again, then use `go-study publish evaluated RUN_ID`. Upload retries check published file digests. Nothing under `logs`, no credentials and no restart state enter the release. [Publication logic](../src/go_study/publication.py) uses the [Hugging Face Hub upload API](https://huggingface.co/docs/huggingface_hub/en/guides/upload) and verifies [Pages](https://docs.github.com/en/rest/pages/pages). Keep the receipts in `GO_DATA/releases`.

## Verify reinforcement learning

[Recompute both losses](audit.md) from the selected positions and public training predictions using `go-study verify-updates RUN_ID --folder PATH`. The per-run report also compares initialized and learned parameters, including effective LoRA updates. After an evaluation release, [reconstruct the matched decisions](audit.md#paired-matches) on the same board with `go-study verify-matches RUN_ID --folder PATH`.

## Recovery and failure

An optimizer step can appear in the terminal before its state is committed. If a save fails, preserve the original journal, selection files and two slots. Check the storage volume and verify the prior manifest before resuming the same job. [A measured restart](../reports/reviews/08-recovery.md) recovered the same boards and order while later predictions diverged. The [current writer](../src/go_study/records.py) checks all archive members before replacing a slot. The [replay check](audit.md#verify-the-development-restart) distinguishes retained and discarded updates. Use the same software and hardware when feasible. [PyTorch](https://docs.pytorch.org/docs/2.16/notes/randomness.html) discusses the limits of repeatability.

Time-stamped `logs/RUN_ID/*.jsonl.zst` segments contain full inputs and outputs. A smaller live snapshot at `logs/live.json` feeds only the local monitor. [Recovery](../src/go_study/records.py) writes two alternating local snapshots of optimizer, parameters, game state, progress and random streams. Checksums guard restart. For future language runs, [the save boundary](../reports/reviews/58-language-checkpoints.md) is each completed group of moves and each optimizer step. Training and evaluation stay stopped after an interruption until explicitly resumed. A printed move can still precede its save. Never load a third-party optimizer snapshot. Retain the failed attempt if recovery is impossible. A cutoff is never scored as a draw.

Use `uv run --no-sync go-study pause RUN_ID` in another terminal for an orderly stop. It takes the original run ID for either phase. [The request](../src/go_study/records.py) is scoped to the current process start time. The [training snapshot](../src/go_study/training.py) retains the current player, optimizer, random streams and partial games. The [evaluation cursor](../src/go_study/evaluation.py) retains unscored positions and elapsed match time. Resume explicitly with `resume RUN_ID` for training or `evaluate RUN_ID` for matches. The worker does not schedule another start.

The effective batch has 64 positions, with smaller groups processed before taking an optimizer step. LoRA changes low-rank matrices inside the language model. The earlier numerical experiments select examples from each fresh block. The [language players](../src/go_study/az_replay.py) sample with replacement over the games available so far. The updated model then plays the next block. [Training code](../src/go_study/training.py) · [Optimizer](../src/go_study/model.py) · [Loss](../src/go_study/learning.py) · [Search](../src/go_study/search.py) · [Statistical analysis](../src/go_study/analysis.py).

## Conditional search comparisons

After all the [original follow-ups](../reports/reviews/17-recovery-matches.md), the [schedule](../reports/runs.md#conditional-gumbel-training) allows extra training only if no player qualified for the held-back repeat. Run `uv run --no-sync go-study pilot search-post` for the post-trained Gumbel comparison. Freeze, audit, rebuild and publish that player exactly as for other development runs before starting `uv run --no-sync go-study challenge post-g --play`. If needed, use `pilot search-base` followed by the same release procedure and `challenge base-g --play`. Run the [CPU checks](audit.md#matched-search-training) and publish the match evidence separately. The [comparison code](../src/go_study/challenges.py) enforces order. The first qualifying candidate uses its own key followed by `-repeat`. The fixed-opponent evaluation command belongs to the ordinary development and study designs.

## Optional decoder performance comparison

After publishing the code and pausing self-play at a recoverable boundary, run `uv run --no-sync python -m go_study.partition_check` to compare the [two graph boundaries](../reports/reviews/38-graph-boundaries.md). The diagnostic uses archived tokens only. Its result is saved under `results/local/partition`. The fixed input length is a speed measurement and has no effect on the unbounded explanation loop.
