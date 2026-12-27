# What went wrong during search

Greedy decoding without a cutoff. Qwen ended its empty-board explanation after 245 tokens. Before search it assigned pass 99.73% and estimated Black’s value at -0.269. On a later batch 3/15 replies were still running when we stopped the worker. One sequence of 14 tokens appeared 47 times in one unfinished reply. The search never selected a move. No game or optimizer update was completed.

We stopped after observing repeated claims about points outside the board, including `e14` and `k5`. The process had not reached the next recoverable turn for its requested pause. No partial reply was used. Repetition in this batch does not prove that the answers would never end. The follow-up uses [Qwen’s public text settings](../../language-protocol.md) with the same starting weights, fresh replay and no limit on response length.

[Raw evidence and board check](experiment.md)
