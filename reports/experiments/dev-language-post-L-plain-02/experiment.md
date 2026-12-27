# Qwen token probabilities in AlphaZero self-play

[Protocol](../../language-protocol.md) · [Implementation check](../../reviews/30-alphazero.md) · [Settings](../../../protocol/language.toml)

Primary language experiment · 2026-12-27 12:19:31 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 0/2 blocks saved, 0 optimizer updates · paused.

Use the released post-trained decoder and a fresh adapter. Every self-play decision for both colors uses search. AdamW updates LoRA. The [design](../../language-protocol.md) fixes the update schedule, signs, batch floor, opening separation, decision rule and comparison with uniform legal play.

### The first completed search without a length limit

Black’s first turn before any Go update. Qwen ended its own explanation after 305 tokens. It favored G3 (30.22%) and estimated win / draw / loss at 96.88% / 2.79% / 0.33% (value +0.965). Self-play sampled G1 from the root visit counts. That move received 1 of 16 visits. A single opening does not measure playing strength. [Prompt, exact output, policy and visits](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/results/checks/language-opening.json).

<pre>

1. **Define the condition.** A move is valid only if neither white nor black has reached a game state with two consecutive passes (i.e., no opponent stone touches both rows or columns, and all cells not in the same row/col are empty). After each player's turn, this must be checked for your color.
2. **Assess potential moves from Black's perspective.** With 80 points available and roughly 70–85 spots unencircled so far, my goal would be to maximize points gained now and secure an even number of turns remaining (even + 80 = 140 more), which usually yields a strong positional advantage.
3. **Select the most promising move.** Since my color is Black, I want to capture any valuable targets and avoid creating too much enclaven territory that could trap myself later on the board. The move should involve placing stones adjacent to existing ones strategically. For example, a sequence like `g6 g7` captures some edges while ensuring enough surrounding terrain remains open for long sequences or further attacks without getting stuck in corners.
4. **Explain the outcome.** By playing well-considered lines like these right away, I prevent your next few moves from leading to two consecutive passes, thereby allowing many turns before you run into those restrictions again. If I make fewer moves per turn, I also increase the total chance of reaching the end of play naturally rather than forcing premature surrender through early double-pass traps.</pre>

**Board check.** The board has 81 empty points plus the option to pass. Qwen says 80 points and suggests playing next to existing stones. There are none. Two consecutive passes end play regardless of the arrangement of stones. The explanation is unreliable.

The parallel opening searches used 55 distinct prompts. In the first game, 16 moves tied for the most visits. On 16 of the 16 visited actions the backed-up value was negative for Black. The high initial value for Black does not agree with those immediate estimates. These are model predictions before play, not final results.

The first saved pause covered 32 moves in 16 parallel games and 512 simulations before any optimizer update. Across roots and leaves, 262 distinct prompts elicited 64,052 response tokens excluding end markers. The longest answer was 4,661 tokens. These games continue from the saved moves. [Evidence](../../../results/checks/language-pause.json)

Before changing the schedule, 63 moves used 1,008 MCTS simulations and 680 new responses with 188,954 tokens excluding end markers. The longest response had 5,012 tokens. Counting each end marker as a draw, the average batch used 16.92% of 16 game slots. Identical requests can share a reply. This measures the workload, independently of GPU utilization. No optimizer step had occurred. [Boundary](../../../results/checks/language-schedule.json) · [Schedule review](../../reviews/39-continuous-search.md)

Process through the second pause. Sampled peaks for dev-language-post-L-plain-02 on the local GPU process interval include GPU % 99, VRAM MiB 4134.8, CPU % 43.4, system RAM GiB 19.044, process GiB 2.168, GPU W 61.155. Estimated whole-GPU energy 12.9966 Wh. Electricity cost unknown without a tariff. These readings include other GPU use and exclude CPU energy. No cloud job was billed.
