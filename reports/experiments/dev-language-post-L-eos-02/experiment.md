# Qwen token probabilities in AlphaZero self-play

[Protocol](../../language-protocol.md) · [Implementation check](../../reviews/30-alphazero.md) · [Settings](../../../protocol/language.toml)

Primary language experiment · training and matched results pending.

Use the released post-trained decoder and a fresh adapter. Every self-play decision for both colors uses search. AdamW updates LoRA. The [design](../../language-protocol.md) fixes the update schedule, signs, batch floor, opening separation, decision rule and comparison with uniform legal play.
