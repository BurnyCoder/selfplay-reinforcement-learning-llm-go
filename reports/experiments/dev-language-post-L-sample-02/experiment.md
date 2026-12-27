# Qwen token probabilities in AlphaZero self-play

[Protocol](../../language-protocol.md) · [Implementation check](../../reviews/30-alphazero.md) · [Settings](../../../protocol/language.toml)

Primary language experiment · 2026-12-27 11:12:08 UTC · dev-language-post-L-sample-02 · 9×9 training with 16-simulation search, 0/2 blocks saved, 0 optimizer updates · stopped with error.

Use the released post-trained decoder and a fresh adapter. Every self-play decision for both colors uses search. AdamW updates LoRA. The [design](../../language-protocol.md) fixes the update schedule, signs, batch floor, opening separation, decision rule and comparison with uniform legal play.
