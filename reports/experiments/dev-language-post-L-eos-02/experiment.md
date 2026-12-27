# Unbounded greedy decoding

### The first uncapped explanation

Greedy decoding without a cutoff. Qwen ended its empty-board explanation after 245 tokens. Before search it assigned pass 99.73% and estimated Black’s value at -0.269. On a later batch 3/15 replies were still running when we stopped the worker. One sequence of 14 tokens appeared 47 times in one unfinished reply. The search never selected a move. No game or optimizer update was completed. [Full prompt, predictions and unfinished replies](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/results/checks/language-greedy.json).

<pre>
This is a 9x9 Go board with White (O) having 7 komi. The board is currently empty except for the last move, which is a pass. This means the board is in a very open state, with no pieces blocking the flow of the game. White has a strong advantage, but the game is still in progress, and the last move was a pass, which is a very weak move in a game where White has a clear advantage.

Black should approach this position by:
1.  **Prioritizing the flow of the game**: Since White has a strong advantage, Black should focus on opening up the board and creating opportunities for Black to challenge White.
2.  **Avoiding unnecessary moves**: The last move was a pass, which is a very weak move. Black should avoid making unnecessary moves that might not lead to a good outcome.
3.  **Creating opportunities for Black**: Black should look for ways to open up the board and create opportunities for Black to challenge White.
4.  **Avoiding mistakes**: Black should avoid making mistakes that might lead to a loss.

The final move and outcome estimate are not provided in the prompt.</pre>

**Board check.** Qwen correctly calls the board empty, then invents a previous pass. The prompt says “Last move: none.”

We stopped after observing repeated claims about points outside the board, including `e14` and `k5`. The process had not reached the next recoverable turn for its requested pause. No partial reply was used. Repetition in this batch does not prove that the answers would never end. The follow-up uses [Qwen’s public text settings](../../language-protocol.md) with the same starting weights, fresh replay and no limit on response length.

Sampled peaks for dev-language-post-L-eos-02 on the local GPU process interval include GPU % 50, VRAM MiB 4273.1, CPU % 51.2, system RAM GiB 22.2, process GiB 2.08, GPU W 34.174. Estimated whole-GPU energy 3.4728 Wh. Electricity cost unknown without a tariff. These readings include other GPU use and exclude CPU energy. No cloud job was billed.
