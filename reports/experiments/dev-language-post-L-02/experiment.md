# Interrupted language player with a fixed cutoff

The stopped 12-token run reached the cutoff on 44/44 root explanations. 5/16 self-play games finished before the pause, with 0 optimizer updates. On the first empty board, Qwen gave pass 76.7% and A1 2.3%. Search visited them 4 and 2 times in 16 traversals. Self-play sampled A1. These games are excluded from later training.

First root output, copied through the cutoff, ` With White having a strong advantage and two passes ending play in`. [Saved game prefixes and complete model outputs](../../../results/checks/language-cap.json) · [Original protocol](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/6842c5f/reports/language-protocol.md).

The controlled pause took effect at a saved turn. Elapsed time was 156.4 seconds. Sampled peaks for dev-language-post-L-02 on the local GPU process interval include GPU % 100, VRAM MiB 3385.1, CPU % 37.5, system RAM GiB 21.937, process GiB 2.068, GPU W 59.462. Estimated whole-GPU energy 1.1278 Wh. Electricity cost unknown without a tariff. These readings include other GPU use and exclude CPU energy. No cloud job was billed.

There is no trained checkpoint or head-to-head score. The [replacement](../../language-protocol.md) starts independently.
