# Written policy scores and value in AlphaZero self-play

[Protocol](../../numeric-protocol.md) · [Design review](../../reviews/42-numeric-design.md) · [Settings](../../../protocol/numbers.toml)

Postponed. Numeric experiment · training and matched results pending.

Use the released post-trained decoder and a fresh adapter. Every self-play decision for both colors uses search. AdamW updates LoRA. The [design](../../language-protocol.md) fixes the update schedule, signs, batch floor, opening separation, decision rule and comparison with uniform legal play.
