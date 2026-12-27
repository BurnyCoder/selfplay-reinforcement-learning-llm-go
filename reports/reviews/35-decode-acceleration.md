# Prospective engineering check for unbounded generation

## Motivation

The [greedy trial](../../results/checks/language-greedy.json) and [sampling amendment](../language-protocol.md) concern sequentially generated text. Hundreds of operations may be scheduled by the host for each generated token. The earlier [full-forward test](../../results/runtime.json) did not establish exact equality. Its disabled path must stay disabled.

Try [piecewise CUDA graphs as used by vLLM](https://docs.vllm.ai/en/latest/design/cuda_graphs/), following [PyTorch’s rules](https://docs.pytorch.org/docs/2.16/notes/cuda.html#partial-network-capture) for fixed shapes, stable tensor addresses, a side stream and replay. Capture only the blocks of [Qwen linear-attention layers](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L937-L991) in a single-token decoding step after prompt prefill. Keep the original [dynamic cache](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/cache_utils.py#L1413-L1531) and original full-attention layers. Refill all recurrent and convolution states from the actual new prompt on each reuse. Prompt prefill, English sampling, policy/value evaluation, backpropagation and search are unchanged. This approach requires no maximum response length.

## Decision fixed before the GPU check

Use only saved [self-play prompts and tokens](../../results/checks/language-greedy.json). Never use a held-out opening or measure game results. Feed the original answer tokens back to both implementations rather than sampling extra games. This is teacher forcing for a numerical check. No parameter update. Compare one-token outputs at batch widths 1, 4, 8 and 16. Test a new prefill and cache reset on a second set of inputs. At each width require exact agreement on all final hidden features for at least 48 steps in total across both inputs. Also check the complete recurrent state at the end of each sequence. This is a finite test of equivalence, not proof.

Measure three paired passes per width with synchronization. Include cache state advancement and the next-token decoder. Exclude graph construction, prompt prefill, sampling and journaling. Report every time. Require at least 1.10 times the speed by the ratio of sums of per-width medians, with no regression in any one median, and no numerical discrepancy. Otherwise remain on ordinary decoding. The timing check is local to this machine. A measured speed ratio is not an end-to-end forecast. Publish the outcome before activating the new path.

For deployment restrict replay to verified widths and the pinned model. Compare a real first step after fresh weights with ordinary execution. Release reserved graphs before learning. Keep the original implementation available for other batch widths. Document any subsequent implementation change and retest it before use.
