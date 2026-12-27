# Training on proven pass outcomes in AlphaZero self-play

[Protocol](../../terminal-protocol.md) · [Review](../../reviews/57-terminal-implementation.md) · [Settings](../../../protocol/terminal.toml)

Postponed. Conditional training on proven pass outcomes · starts only after a failed searched majority against the starting Qwen in either primary panel. CPU check on the primary player’s first 284 positions. 124 policy targets would change. At 95 positions, search tried a pass that would allow the opponent to win by passing. At 29 others a second pass would lose, and at 12 it would win. The two checks agreed on all 256 sampled positions, including repeats. This check made no network updates and measured no wins.

Use the released post-trained decoder and a fresh adapter. Every self-play decision for both colors uses search. AdamW updates LoRA. The [design](../../language-protocol.md) fixes the update schedule, signs, batch floor, opening separation, decision rule and comparison with uniform legal play.

## Before training

We test whether learning from provably bad and immediately winning passes helps against the same starting Qwen. The first collection is shared. Only its incremental training cost is charged here. After the first updates the new actor plays a separate second block. No pass is banned. All evaluations use the unchanged search on both sides.

Of 284 positions, 284 were eligible and 136 fit the focus rule. 0 winning passes were unvisited. 0 losing passes had no visited alternative. The correction affected 181 of 256 draws with replacement. Mover outcomes among those 256 draws were 84 wins, 0 ties and 172 losses.

[CPU replay](../../../results/checks/terminal-projection.json)
