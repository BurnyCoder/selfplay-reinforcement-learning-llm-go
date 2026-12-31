# What the postponed language experiment establishes

The [first block](../../results/checks/dev-language-post-L-plain-02-first.json) documents learning updates. The [saved state](../../results/checks/language-postponed.json) stops during the next collection. The [planned match against the initial player](../language-protocol.md#question-and-decision) has no score. Neither a change in weights nor a self-play win answers that question.

## Independent checks

Run the [read-only check](../../src/go_study/check_language_evidence.py) in the [locked environment](../../docs/reproduce.md#local-setup).

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:JAX_PLATFORMS = 'cpu'
uv run --no-sync python -m go_study.check_language_evidence
```

The public check adds the per-game lengths and simulation budgets in the saved state. It separates finished games from an unfinished game and counts repeated draws in the [training batches](../../results/checks/dev-language-post-L-plain-02-first.json). The [retired run](../../results/checks/language-cap.json) reached its length limit at every recorded root. The [greedy attempt](../../results/checks/language-greedy.json), [interrupted sampling attempt](../../results/checks/language-sampling.json) and [earlier chat answers](../../results/checks/language.json) belong to separate records.

On the original machine, append `--local` for the additional checks below. These passed against the original private artifacts. A public clone lacks the full trajectories of this postponed run, its journals, console logs and recovery files. The check compared both recovery digests with their manifest and both export digests with the block record. It read the current checkpoint's progress with [PyTorch tensor metadata only](https://docs.pytorch.org/docs/main/meta.html). No player ran.

| Question | Evidence and result |
|---|---|
| Did future information enter the recorded prompts? | Every retained root prompt matched the [question](../../src/go_study/az_tokens.py) built from the preceding moves and the [pinned chat template](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/chat_template.jinja). The learner received the same prompt and explanation tokens. This check covers the stored inputs. It cannot establish what appeared in pretraining. |
| Did the training samples match the record? | The [replay stream](../../src/go_study/az_replay.py) reproduced the ordered draws from the first block alone. Using the logged learner scores, legal moves, visit fractions and signed outcomes reproduced the policy and value terms and their sum within the [reported rounding error](../../results/checks/dev-language-post-L-plain-02-first.json). The [optimizer](../../src/go_study/model.py) applies decoupled weight decay separately from these terms, a difference from [AlphaZero, Eq. 1](https://arxiv.org/pdf/1712.01815#page=3). |
| Did search predict results better? | Averaged over first-block turns, the visit-weighted return had lower squared error than the network value. Both had higher error than predicting zero. The [recorded values](../../results/checks/dev-language-post-L-plain-02-first.json) concern those self-play turns. Longer games contribute more observations and consecutive turns share a game result. |
| Was there overlap with the planned language matches? | No retained pre-move board matched a primary, reserve or uniform opening endpoint under [board symmetries with the same side to play](../../src/go_study/openings.py). Short move prefixes did overlap. This check covers the [scheduled openings](../../src/go_study/az_match.py) and saved decision roots only. Search leaves and future training are outside that comparison. |
| What survived the interruptions? | Reading each [compressed stream](https://python-zstandard.readthedocs.io/en/latest/decompressor.html) in full reproduced the console bytes after newline normalization. The final logged moves beyond the [retained boundary](../../results/checks/language-postponed.json) are excluded. Explanation lengths count one answer per distinct prompt before the first update. They do not measure total work across retries. |

## Interpreting the examples

The [selected pass examples](../../results/checks/language-late-passes.json) compare a played move with the immediate score of a second consecutive pass. Applying [Tromp–Taylor rules](https://tromp.github.io/go.html) and the [study komi](../../protocol/study.toml) confirms an immediate loss for Black if passing instead of J5, an immediate win for White if passing instead of B6, and an actual loss for Black by passing. Playing on leaves the winner undecided at that turn. These handpicked examples cannot estimate a rate or establish that a written explanation caused the choice.

The [sampler](../../src/go_study/az_sampling.py) uses the [Qwen text settings for non-thinking mode](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/README.md). The study separately chose its stopping rule. The [policy and value readouts](../../src/go_study/az_model.py) use the same explanation with separate cues. The [search](../../src/go_study/az_search.py) adapts [Hu's implementation](https://github.com/michaelnny/alpha_zero/blob/41ec8d65b3db3ef94949e006f25475c0a4624bb0/alpha_zero/core/mcts_v2.py#L363-L448), allowing early passes and starting a fresh tree. Logged scores permit arithmetic checks without reproducing the decoder, gradients or hardware timing.

The [conditional pass experiment](../terminal-protocol.md) has a [projection of training targets](../../results/checks/terminal-projection.json). The [written-score interface](../numeric-protocol.md) has a [digit encoding and gradient estimator](../../src/go_study/az_numbers.py). Neither constitutes a played comparison. The [original registered test](../preregistration.md) has its own decision rule and cannot use these observations.
