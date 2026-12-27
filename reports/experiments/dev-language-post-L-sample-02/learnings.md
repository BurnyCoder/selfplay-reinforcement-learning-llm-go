# Where the first sampled search failed

Sampling until Qwen stopped. The empty-board response ended naturally after 268 tokens. Qwen gave pass 97.46% before search and estimated Black’s value at -0.518. In a later batch 11/15 replies ended and 4 were still in progress at the last snapshot. The longest unfinished prefix contained 6,046 tokens. The GPU ran out of memory before the first move. No training update followed.

The board was empty. Qwen invented blocks for both colors and discussed checkmate, which is not a Go rule. White’s bonus is a score adjustment.

An unrelated decoder timing task overlapped part of the run and had finished before this error. Both shared the GPU, so the peaks include that workload. The old decoder continued extending the cache for every row after individual replies ended. In the follow-up, remove completed rows and give exact stone lists and last-move facts. Changing inputs and memory handling together precludes attributing a speed change to one factor.

[Saved input, replies, hardware and error](../../../results/checks/language-sampling.json) · [Memory review](../../reviews/35-decode-acceleration.md) · [Rules](https://tromp.github.io/go.html)
