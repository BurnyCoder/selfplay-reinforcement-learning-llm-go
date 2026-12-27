# What the language experiment tests

Primary language experiment · 2026-12-27 17:19:30 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates, 6/16 games entering move 48 in the current batch · in progress. At the 17:19:24 UTC save for this block, 10/16 games had ended, with 492 moves and 7,872 simulations across all started games. Across 4 recorded training intervals through 2026-12-27 17:19:30 UTC, the meter covered 5.09 hours. Estimated whole-GPU energy was 283.74 Wh and sampled peak VRAM was 8,063 MiB. These readings include other GPU use and exclude CPU power and gaps between processes.

An earlier player with two extra Go heads lost every searched game against its start in the [first comparison](../head-to-head/experiment.md). We therefore test a player using only the existing vocabulary. The [separate chat probe](../dev-language-probe-post-A-02/experiment.md) motivates recording the actual pre-search reason and all outcomes, including truncated answers.

First block · Block one used the starting player. It played 16 games and searched 284 turns with 4,544 simulations. For 3,450 distinct root and leaf prompts Qwen generated 1,161,911 tokens, median 188, longest 7,902, excluding end markers. Qwen favored the mover on 280/284 turns. Mean squared error on the final result was 1.619 for the network, 1.024 for the average search return and 1.000 for a constant zero prediction. Then 4 AdamW steps on 256 replay draws (171 distinct turns) changed 30/30 LoRA modules. This verifies an update. Strength needs separate games. [Evidence](experiment.md#first-block)

White played G3 (gg) on turn 2. On the next turn Black wrote “I want to play gg.” White already occupied that point. The legal mask gave it zero probability and search never visited it. Black’s highest legal prior was J1. MCTS played D2. White eventually won. The result cannot tell us whether either explanation helped.

After 4 AdamW updates, both players used the same Qwen weights. Black on move 31 played J5. A pass would have lost by 5 points. White on move 32 played B6. A pass would have won by 7 points. Black on move 35 passed and lost by 1 point. These examples were selected after inspection. Only immediate scores are known at these decisions. [Decision check](../../reviews/54-late-passes.md)

[Protocol](../../language-protocol.md) · [Implementation check](../../reviews/30-alphazero.md) · [Settings](../../../protocol/language.toml)
