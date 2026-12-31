# Independent review of Qwen, the training objective and saved updates

29 December 2026 · [Source at review](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/tree/9d94b7c345068c8229ecbbdb3051c63c0d796c83)

## Scientific judgment

**The retained losses are reproducible from the archived predictions. The language player's strength remains unknown.** I found no discrepancy in the reviewed objective, label signs or vocabulary projection that calls for discarding these updates. This conclusion covers the code and saved records specified below. It does not certify every neural prediction, gradient, optimizer state or accelerator kernel.

The [language experiment](../language-protocol.md) requires outright majorities against its own starting player on two successive panels. The [stopping record](../../results/checks/language-postponed.json) covers an incomplete second block and no such match. The [registered direct-play hypothesis](../preregistration.md) instead concerns independent Base A training seeds. Neither question can be decided by the first language update, an earlier numerical match, or a loss curve.

This loss reconstruction used CPU calculations on stored records without loading a neural network. A [separate check](independent-readout.md) recomputed four predictions with the saved explanation tokens on CPU. No training was run. I treated the protocol, program, raw games and archived predictions as separate sources and checked agreement between them independently of prior audits.

**Subsequent evidence audit.** The [prediction differences](../../results/checks/cpu-readout.json) remain **Unverified** because the archive lacks the full CPU vectors. The [loss reconstruction](evidence-audit.md#reconstructing-the-evidence) uses the recorded training scores independently of this comparison.

## Which parts of the model learned?

The [loader](../../src/go_study/model.py) takes the text decoder from the pinned [post-trained](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/config.json) or [Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/blob/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68/config.json) release. It loads the complete decoder parameter set strictly. The visual tower is outside this calculation. The backbone uses bfloat16 parameters. Trainable adapters and the separate numerical heads use float32.

For a frozen projection $W$, [LoRA](https://arxiv.org/pdf/2106.09685#page=4) adds $(\alpha/r)BA$. With the [registered rank and scale](../../protocol/study.toml), this is $2BA$. The [PEFT initializer](https://huggingface.co/docs/peft/v0.22.0/package_reference/lora) uses a Kaiming-uniform A and zero B, consistent with the [reference implementation](https://github.com/microsoft/LoRA/blob/main/loralib/layers.py). The paper describes Gaussian A. Both choices give zero initial contribution. In the [Qwen architecture](https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/qwen3_5/modeling_qwen3_5.py), the fused linear-attention projection also adapts the keys. The full-attention query projection includes the output gate.

The parameter count follows directly from those shapes. An adapter for a matrix of shape $m\times n$ has $r(m+n)$ parameters. Here $8[18(1024+6144)+6(1024+4096+1024+512)]=1{,}351{,}680$. The two extra linear heads in [the numerical pilot](../../results/runs/dev-pilot-post-A-02.json) add $(82+1)(1024+1)=85{,}075$ including biases. The [language player](../../src/go_study/az_model.py) omits both heads. Its [first recorded update block](../../results/checks/dev-language-post-L-plain-02-first.json) reports nonzero changes to all 30 effective adapter matrices. This establishes that parameters changed. It cannot establish usefulness.

### Where the targets enter

- The [numerical player](../../src/go_study/model.py) reads the last unpadded board token. Arm A uses new policy logits and a scalar tanh value. The separate [arm B design](../preregistration.md) gathers vocabulary rows for single-character move labels and keeps the scalar head. Neither design needs an English answer. The [separate probe](../../src/go_study/language_probe.py) asks for text on selected positions and cannot explain the earlier actions causally.
- The [language codec](../../src/go_study/az_tokens.py) uses [SGF coordinate order](https://www.red-bean.com/sgf/go.html) and a literal pass token. It validates one [natural terminator](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/tokenizer_config.json), removes that terminator and preserves the exact earlier token IDs. At each of the two cues it selects rows of the tied embedding matrix. The policy normalizes over legal actions. The three outcome scores yield $v=p_\mathrm{win}-p_\mathrm{loss}$, matching the [expected signed result](https://lczero.org/dev/lc0/search/alphazero/). Squared error on this scalar leaves the three probabilities underdetermined. For example, a certain draw and equal chances of winning and losing both give zero.
- [Explanation sampling](../../src/go_study/az_sampling.py) uses the [Qwen non-thinking text settings](https://huggingface.co/Qwen/Qwen3.5-0.8B#best-practices). A prompt-specific generator and once-per-token presence penalty affect the generated prefix. The two readouts use fresh unpenalized scores. The [queue](../../src/go_study/decode_flow.py) handles termination and can reuse completed replies. “Uncapped” means no imposed response length. The model context and available memory still bound completion.
- [Replay](../../src/go_study/rollout.py) supplies the learner with the recorded prompt and token IDs, legal mask, normalized visit counts and final result signed for the mover. The selected move, eventual reward and visits do not enter the language input. The [training code](../../src/go_study/model.py) backpropagates through scoring the fixed prefix. It assigns no direct reward for correct prose and does not differentiate the discrete sampling decisions. A fluent response can coexist with a poor move. The [saved occupied-point example](../experiments/dev-language-post-L-plain-02/experiment.md#first-block) also illustrates why a legal move does not certify correct reasoning.

## Independent calculation

With the original local journal, run `uv run --no-sync python -m go_study.independent_loss`. The [standalone calculation](../../src/go_study/independent_loss.py) checks game labels, ordered sampling with replacement, the exact prompts and tokens, the training losses and first-maximum agreement against the saved block. It uses no model. The [numerical commands](../../docs/audit.md#independent-scientific-review) work from published run files.

For a position with legal set $A$, logits $l$, visits $n$, predicted value $v$ and mover result $z$, I computed

$$
 \pi_i=n_i/\sum_j n_j,\qquad
 L=\sum_{i\in A}\pi_i\left(\log\sum_{j\in A}\exp l_j-l_i\right)+(v-z)^2 .
$$

This matches the data terms of [AlphaZero equation 1](https://arxiv.org/pdf/1712.01815#page=3). The [loss implementation](../../src/go_study/learning.py) masks illegal logits before normalization. [AdamW](https://arxiv.org/pdf/1711.05101) applies decoupled weight decay, which differs from adding the paper's L2 term to this loss. The [update loop](../../src/go_study/model.py) weights each microbatch mean by its fraction of the full batch. The [memory splitter](../../src/go_study/decode_memory.py) may put long examples alone. Each position retains the same weight. Numerical runs clip the gradient norm. The language arm checks finiteness without clipping.

I verified game and selection digests, joined the ordered selected IDs to positions including duplicates, checked targets against visits and recovered the result from the score sign and ply parity. I used double-precision scalar log-sum-exp on legal moves, accumulated each effective batch and compared against the archived step metrics. The retained numerical inputs were the [run archives](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/tree/main/runs) in `results/local/<run>/`. For the unfinished language experiment I used the local `train_batch` events in the journal beginning `2026-12-27T13-39-03.486Z` through the first `block` event. I also matched the logged input dictionaries to the original prompt and token IDs. Public readers can check the [interim digest and error summaries](../../results/checks/dev-language-post-L-plain-02-first.json). Repeating this last calculation requires the matching raw records.

<!-- begin losses -->
| Retained trajectory | Steps | Training draws | Largest absolute difference in mean loss |
|---|---:|---:|---:|
| [Post-trained timing](../../results/runs/dev-timing9-post-A-01.json) | 82 | 5,248 | 8e-07 |
| [Post-trained pilot](../../results/runs/dev-pilot-post-A-02.json) | 768 | 49,152 | 8.42e-07 |
| [Base control](../../results/runs/dev-control-base-A-03.json) | 48 | 3,072 | 7.14e-07 |
| [Language block one](../../results/checks/dev-language-post-L-plain-02-first.json) | 4 | 256 | 6.96e-07 |
<!-- end losses -->

The differences are consistent with [floating-point reduction effects](https://github.com/pytorch/pytorch/blob/main/docs/source/notes/numerical_accuracy.md). They test arithmetic given outputs. They supply no independent count of training replicates. The first-maximum agreement statistic also reproduced exactly. It is tie-sensitive. On the first language block, 101 of the 256 draws had multiple moves tied at the largest visit count. Choosing another tied move counts as disagreement.

For the first language block I replayed the stones with [sgfmill](https://mjw.woodcraft.me.uk/sgfmill/doc/1.1.1/boards.html), checked nonrepetition on placements, final passes and komi, and compared the prompt's stone lists and mover with every replayed board. The played coordinates, legal softmax and signed values agreed with the stored fields. On all turns the mean squared errors were 1.6194 for Qwen, 1.0241 for the visit-weighted return and 1 for constant zero, reproducing the [recorded diagnostics](../../results/checks/dev-language-post-L-plain-02-first.json). The search estimate improved on the network here and still exceeded the zero predictor's error. These are dependent turns in games the actor helped determine. This is a descriptive comparison of predictions before the update.

## Follow-up experiments and reproducibility limits

**Conditional pass experiment.** The [conditional trigger](../../src/go_study/az_terminal.py) requires completed comparison panels. Under the [rules](https://tromp.github.io/go.html), an opponent who can end play by passing and win has a winning reply to a first pass. This does not imply that another action wins. The [registered rule](../terminal-protocol.md) removes visit mass from a proven loss or concentrates it on a visited immediate win. It retains the original result and leaves pass legal.

I independently scored each first-block prefix with sgfmill, regenerated the two [sampling streams](../../src/go_study/az_replay.py) and matched the ordered IDs to the original selection and the [conditional preview](../../results/checks/terminal-projection.json). The original sample contained 128 winning and 128 losing mover labels. The conditional sample contained 84 winning and 172 losing labels, shifting the mean from 0 to −0.34375 even though no individual value label changed. The intervention changes both the policy targets and the distribution of training examples. Any later effect would concern that combination. The preview measures no improvement.

The [original table](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/9d94b7c345068c8229ecbbdb3051c63c0d796c83/src/go_study/az_passes.py) displayed losing second passes without the opportunity denominator. The [corrected table](../../src/go_study/az_passes.py) displays both counts for each player. An empty denominator leaves the prediction unresolved.

**Digit experiment.** The [implementation](../../src/go_study/az_numbers.py) asks for next-token scores at successive fixed cues and never feeds back an earlier rating. It uses argmax digits in the forward pass and the derivative of their softmax expectation in the backward pass. For digit $k$ that derivative is $p_k(k-\sum_j j p_j)$. The [registered estimator](../numeric-protocol.md) is a biased [straight-through approximation](https://arxiv.org/pdf/1308.3432#page=7). No trained comparison follows from its algebra or from tests on supplied logits.

**Restarts.** I aligned the [first restart](../../results/checks/language-resume.json) and [second restart](../../results/checks/language-replay.json) by game and ply, keeping the first divergent decision and excluding subsequent decisions from that game. The reason-token digests matched on all 11 and 21 comparable histories respectively. Visits differed on 3 and 5, and actions differed on 1 and 0. Prompt-level seeds alone cannot guarantee identical play. The comparison does not isolate a cause. Two local journal tails ended inside incomplete `explaining` events during second-block collection. The [search record parser](../../src/go_study/az_trace.py) excludes that event type. Neither tail enters the retained first-block updates. A future continuation should verify the saved trajectory and explicitly identify which replayed attempts supplied labels. [Postponement remains in force](../../results/checks/language-postponed.json).

### Reproduce the summary from the checked records

Run the following Python from the project root using the locked environment. It reads the published loss summaries and, when the local first block is available, recounts ties and label frequencies. The independent loss calculation above used the raw pre-update predictions in addition to these inputs.

```python
from collections import Counter
import json
from pathlib import Path
import zstandard as zstd

root = Path("results")
run = "dev-language-post-L-plain-02"
first = json.loads((root / "checks" / f"{run}-first.json").read_bytes())
for name in ("dev-timing9-post-A-01", "dev-pilot-post-A-02", "dev-control-base-A-03", run):
    if name == run:
        loss = first["losses"]
    else:
        loss = json.loads((root / "runs" / f"{name}.json").read_bytes())["audit"]["replay"]
    print(name, loss["steps"], loss["examples"], loss["maximum_error"]["loss"])

blocks = root / "local" / run / "blocks"
if (blocks / "01.jsonl.zst").exists() and (blocks / "01.selection.json").exists():
    positions = {}
    with zstd.open(blocks / "01.jsonl.zst", "rt", encoding="utf-8") as games:
        for game in map(json.loads, games):
            for ply, decision in enumerate(game["decisions"]):
                counts = decision["visits"]
                positions[f"{game['id']}/{ply}"] = (
                    (-1)**ply * game["winner"], counts.count(max(counts)) > 1
                )
    original = json.loads((blocks / "01.selection.json").read_bytes())
    preview = json.loads((root / "checks" / "terminal-projection.json").read_bytes())
    for sample in (original, preview["examples"]):
        labels, ties = zip(*(positions[key] for key in sample))
        print(Counter(labels), sum(labels) / len(labels), sum(ties))
```
