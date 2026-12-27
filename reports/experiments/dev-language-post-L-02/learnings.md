# Why the stopping rule changed

The stopped 12-token run reached the cutoff on 44/44 root explanations. 5/16 self-play games finished before the pause, with 0 optimizer updates. On the first empty board, Qwen gave pass 76.7% and A1 2.3%. Search visited them 4 and 2 times in 16 traversals. Self-play sampled A1. These games are excluded from later training.

The first answer ends in the middle of a sentence. [Saved game prefixes and complete model outputs](../../../results/checks/language-cap.json). The replacement preserves every generated word until Qwen ends its message. It also removes the letter mask and the instruction to be brief. The combined changes preclude attributing future differences to the length rule alone.
