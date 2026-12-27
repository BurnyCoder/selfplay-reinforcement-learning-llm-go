# Study summary

**0/180 study runs evaluated** · 0/60 initial · 0/120 deferred · 0 study models trained · 180 evaluations outstanding · 1 development run trained.

Latest record **dev-timing9-post-A-01**. It completed 48 games and 82 optimizer updates in 43.7 minutes of recorded block time. The timing rule selects 9×9 and 3,072 positions per block. This measures throughput only.

**Last operational snapshot** · 2026-12-27 01:04:35 UTC · dev-pilot-post-A-02 · 9×9 training with 16-simulation search, 3/16 blocks saved, 148/768 optimizer updates, 9,472/49,152 training positions processed, 3,140 collected for a 3,072-position sample in this block · in progress. At 28.8 min per self-play block over 2 completed blocks, projected remaining training time was 5.97 h. Game lengths vary. Evaluation and publication take additional time.

Post-trained Qwen starts with search-guided reinforcement learning. A rule engine supplies legal moves. Training fits the search visits and signed final outcomes. We evaluate with search first, then test direct play. Base starts independently. [Methods](standardized-methods-review.md) · [Order](amendments.md) · [Evidence](../results/study.json) · [Scripted check](../results/rehearsal.json)

| Run | Type | Board | Games | Updates | Minutes | Search | Direct |
|---|---|---:|---:|---:|---:|---|---|
| dev-timing9-post-A-01 | timing | 9×9 | 48 | 82 | 43.7 | Timing only | Timing only |

In the last block of dev-timing9-post-A-01, 160/160 opening decisions with alternatives put all 16 visits on the first move explored. The second traversal repeated that move 160/160 times with the recorded value term and 19/160 times with that term set to zero. Removing it prevented 141 repeats and introduced 0. This exploratory replay measures search behavior. It cannot establish a change in playing strength. [Positions and paired counts](experiments/dev-timing9-post-A-01/search.md).
In 3 of 3 pilot blocks, search predicted self-play outcomes with lower mean squared error than the network alone. A second pass would have won immediately in 361 positions. Search visited pass in 69 and the player chose it in 68. Taking the first guaranteed win for either side would have changed 44 of 128 results. The player with that opportunity later drew 24 games and lost 20. This replay measures decisions in the recorded games. Playing strength requires separate matches. [Outcome and pass analysis](experiments/dev-pilot-post-A-02/values.md).
A checkpoint write failed in block 2 of dev-pilot-post-A-02. We repeated 48 updates on the same positions in the same order. The highest-scoring legal move differed on 96 of 3,072 positions (3.125%). Only the resumed updates feed the next player. This measures sensitivity during training. [Restart analysis and time cost](reviews/08-recovery.md).

Repeating each measured 9×9 group until a block covers 3,072 positions gives 6.87–8.53 h per model and 1,237–1,536 h if every remaining assignment ran at these speeds. These are scenarios, not a confidence interval. They charge a whole final group including surplus updates. Actual game lengths and update costs may vary. Evaluation, releases and downtime are additional. Recheck after each completed block.

## Matched model comparisons

Mean changes are percentage points on the fixed tactical and classical MCTS panel. Each row aggregates only evaluated study seeds. [Protocol](preregistration.md) · [Matched effects and thresholds](comparisons.md) · [Raw records](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay)

| Starting weights | Arm | Intervention | Trained | Evaluated | Search Δ | Direct Δ |
|---|---|---|---:|---:|---:|---:|
| Post | A | Self-play | 0/18 | 0/18 | Pending | Pending |
| Base | A | Self-play | 0/18 | 0/18 | Pending | Pending |
| Post | B | Token moves | 0/8 | 0/8 | Pending | Pending |
| Base | B | Token moves | 0/8 | 0/8 | Pending | Pending |
| Post | H | Heads only | 0/8 | 0/8 | Pending | Pending |
| Base | H | Heads only | 0/8 | 0/8 | Pending | Pending |
| Random | A | Self-play | 0/8 | 0/8 | Pending | Pending |
| Post | G | Gumbel | 0/8 | 0/8 | Pending | Pending |
| Base | G | Gumbel | 0/8 | 0/8 | Pending | Pending |
| Post | X | Full training | 0/8 | 0/8 | Pending | Pending |
| Base | X | Full training | 0/8 | 0/8 | Pending | Pending |
| Random | X | Full training | 0/8 | 0/8 | Pending | Pending |
| Post | C | Relabel A | 0/8 | 0/8 | Pending | Pending |
| Base | C | Relabel A | 0/8 | 0/8 | Pending | Pending |
| Post | D | Relabel B | 0/8 | 0/8 | Pending | Pending |
| Base | D | Relabel B | 0/8 | 0/8 | Pending | Pending |
| Post | E | Imitate, head | 0/8 | 0/8 | Pending | Pending |
| Base | E | Imitate, head | 0/8 | 0/8 | Pending | Pending |
| Post | F | Imitate, tokens | 0/8 | 0/8 | Pending | Pending |
| Base | F | Imitate, tokens | 0/8 | 0/8 | Pending | Pending |
