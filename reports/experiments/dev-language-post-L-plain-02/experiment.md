# Qwen token probabilities in AlphaZero self-play

[Protocol](../../language-protocol.md) · [Implementation check](../../reviews/30-alphazero.md) · [Settings](../../../protocol/language.toml)

Primary language experiment · 2026-12-27 15:31:08 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates, 13/16 games entering move 14 in the current batch · in progress. At the 15:28:54 UTC save for this block, 5/16 games had ended, with 188 moves and 3,008 simulations across all started games. Across 4 recorded training intervals through 2026-12-27 15:31:08 UTC, the meter covered 3.28 hours. Estimated whole-GPU energy was 177.83 Wh and sampled peak VRAM was 8,063 MiB. These readings include other GPU use and exclude CPU power and gaps between processes.

Use the released post-trained decoder and a fresh adapter. Every self-play decision for both colors uses search. AdamW updates LoRA. The [design](../../language-protocol.md) fixes the update schedule, signs, batch floor, opening separation, decision rule and comparison with uniform legal play.

## First block

Block one used the starting player. It played 16 games and searched 284 turns with 4,544 simulations. For 3,450 distinct root and leaf prompts Qwen generated 1,161,911 tokens, median 188, longest 7,902, excluding end markers. Qwen favored the mover on 280/284 turns. Mean squared error on the final result was 1.619 for the network, 1.024 for the average search return and 1.000 for a constant zero prediction. Then 4 AdamW steps on 256 replay draws (171 distinct turns) changed 30/30 LoRA modules. This verifies an update. Strength needs separate games.

Retained first block time was 131.24 min. The 4 small batches containing either of the two longest sampled response lengths (7,902 and 7,727 tokens) accounted for 696.9 of 935.8 seconds (74.5%) across 143 recorded intervals before a batch log entry. These elapsed times include overhead and do not isolate kernel time. The largest observed absolute discrepancy in the CPU loss replay was about 6.96e-07.

[Data](../../../results/checks/dev-language-post-L-plain-02-first.json) · [Independent review](../../reviews/49-long-learner.md)

![Training](../../../docs/assets/training-dev-language-post-L-plain-02.png)

| Block | Games | Positions | Black / draw / White | Passes | Mean prior on pass | Visited moves | Reasons / mean tokens | Policy loss | Value MSE |
|---:|---:|---:|---|---:|---:|---:|---|---:|---:|
| 1 | 16 | 284 | 2 / 0 / 14 | 57 | 35.70% | 12.07 | 263 / 348.9 | 3.4274 | 1.4740 |

Token means exclude the end marker. Reasons count distinct texts. Visited moves is a mean per root.

### Outcome predictions on every played turn

| Block | Turns | Mean value | Favors mover | Mean search return | Opposite signs | Value MSE | Search MSE | Zero MSE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 284 | +0.739 | 98.6% | -0.435 | 77.1% | 1.6194 | 1.0241 | 1.0000 |

Each turn counts once, so a long game contributes more turns. Value is the network’s prediction for the mover. Search return is the average edge return weighted by visits. Opposite signs means their product is strictly negative. Mean squared error (MSE) compares each prediction to the mover’s final result, win +1, draw 0 or loss −1. The zero column always predicts a draw. These are exploratory checks of self-play. Each game’s choices help determine the target. Differences between blocks can reflect changes in positions or opponents.

[Definitions and timing](../../reviews/37-first-search.md) · [Recompute](../../../src/go_study/az_diagnostics.py)

### Independent replay of the tree searches

| Panel | Searched moves | Simulations | Requests | Terminal leaves | Mean depth | Top visit ties | All visits distinct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Block 1 | 284 | 4,544 | 4,359 | 469 | 1.22 | 46.1% | 45.4% |

The CPU replay used the saved replies, including cache hits, and independently reconstructed the selected moves, all root visits, average edge returns and training targets. Each search requests a root prediction. Each simulation then needs either one new leaf prediction or the exact terminal result. Depth counts edges traversed. A top tie means more than one move received the maximum number of visits. The final column requires every visit to go to a different move. The head-to-head counts include both checkpoints. The random opponent never searches. [Protocol and limitations](../../reviews/48-search-replay.md).

### Explanation lengths at roots and leaves

| Panel | Distinct actor inputs | Tokens | Median | Longest |
|---|---:|---:|---:|---:|
| Block 1 | 3,450 | 1,161,911 | 188 | 7,902 |

Count each distinct player and prompt once within the row. This counts complete English responses at internal search positions as well as played turns. It excludes the terminal token, cues, policy and value outputs. A cache hit can fulfill several requests. Different panels may reuse a prompt. Total token counts need not equal GPU work.

### Starting player on consecutive turns

White played G3 (gg) on turn 2. On the next turn Black wrote “I want to play gg.” White already occupied that point. The legal mask gave it zero probability and search never visited it. Black’s highest legal prior was J1. MCTS played D2. White eventually won. The result cannot tell us whether either explanation helped.

![Consecutive turns](../../../docs/assets/first-dev-language-post-L-plain-02.png)

**Eventual win for the mover** · `dev-language-post-L-plain-02/b01/g0000000`, turn 2.

```text
<|im_start|>user
You are playing the board game Go (Weiqi) as White on a 9x9 board.
Score one point per stone and per empty point surrounded by your color. White receives 7 extra points.
Two consecutive passes end the game. A point is written as column a to i from left to right, then row a to i from top to bottom.
History to undo, newest first (X restores Black, O White, . empty): .gi.
Black stones (1): gi
White stones (0): none
Every other intersection is empty.
Black played gi. White to play.
As the player to move, explain in English what you want to achieve on this turn and why.<|im_end|>
<|im_start|>assistant
<think>

</think>

Reason:
```

Qwen before search

<pre> As you play this turn, your immediate objective is to create a strong shape for **O's (White)** through an aggressive cross-pattern connection. By playing at the center intersection **(5,4)**, your goal is not just to extend lines vertically or horizontally on both sides, but to force Black into confusion by simultaneously cutting off their main body and threatening a sharp fork in one direction. This forces Black (Black) to respond, preventing them from effectively counterattacking with a thick wall, thereby establishing two long connected groups while giving White the initiative on the next move. The key is maintaining flexibility in movement options after pressing out Black's stones to avoid committing them all away from the attack line.</pre>

Favorite move G3. Win / draw / loss 88.52% / 8.30% / 3.17%. Value +0.854. Search chose ` gg` (G3) with 1/16 visits and 16.79% prior probability.

**Eventual loss for the mover** · `dev-language-post-L-plain-02/b01/g0000000`, turn 3.

```text
<|im_start|>user
You are playing the board game Go (Weiqi) as Black on a 9x9 board.
Score one point per stone and per empty point surrounded by your color. White receives 7 extra points.
Two consecutive passes end the game. A point is written as column a to i from left to right, then row a to i from top to bottom.
History to undo, newest first (X restores Black, O White, . empty): .gg / .gi.
Black stones (1): gi
White stones (1): gg
Every other intersection is empty.
White played gg. Black to play.
As the player to move, explain in English what you want to achieve on this turn and why.<|im_end|>
<|im_start|>assistant
<think>

</think>

Reason:
```

Qwen before search

<pre>
White will likely push the board into an extreme shape with very few liberties and no "giving away" points. This creates a huge advantage for Black by increasing the value of empty stones you control, potentially setting up future chains or winning material (since 9x9 points = White gets 7 extra = Black gets only normal territory + your own stones in this game). I want to play **gg**.</pre>

Favorite move J1. Win / draw / loss 90.38% / 3.20% / 6.41%. Value +0.840. Search chose ` dh` (D2) with 1/16 visits and 0.17% prior probability.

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

## Long explanations and training memory

At 13:26:47 UTC, 214 played positions had a median explanation of 192 tokens excluding the end marker. The longest complete input had 181 prompt tokens, 7,902 generated tokens and a cue of 3 tokens. If selected alongside a shorter answer, the two positions and their two continuations would require 32,344 padded token slots at once. Processing the long position separately requires 16,172 for it. No explanation is shortened. These are input shapes, not measured GPU memory. [Input lengths](../../../results/checks/language-accumulation.json) · [Gradient check](../../reviews/44-long-replay.md)

Before the first update, an independent CPU replay reproduced all 237 moves and 3,792 simulations through the 13:35:51 UTC save. On 111/237 turns (46.8%), each simulation chose a different root move. In 109 of those turns every visited edge had a negative return for the mover. Search averaged 1.21 edges per simulation. These exploratory measurements describe the starting player. [Early searches](../../../results/checks/language-search-prefix.json) · [Reconstruction](../../reviews/48-search-replay.md)

### A correct move can follow a wrong explanation

Before the first update, 2 self-play games had finished at the scheduling check. G8, pass, pass gave Black a win by 74. E3, J4, pass, pass gave White a win by 7. In each, search found the winning second pass despite a factual mistake in Qwen’s English answer. The first pass let the opponent end the game. These are training positions and cannot establish improvement over the starting model.

[All prompts, token IDs, visits and outcomes](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/results/checks/language-schedule.json) · [Experiment](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-L-plain-02/experiment.md)

**G8 → pass → pass · Black won by 74**

Qwen says there are four empty points and only one move. There are 80 empty points and 81 legal actions including pass.

First pass · White · 27.58% prior probability of pass · 1/16 visits · mean return -0.894 for the mover.

**White before passing · 170 generated tokens**

<pre>&lt;|im_start|&gt;user
You are playing the board game Go (Weiqi) as White on a 9x9 board.
Score one point per stone and per empty point surrounded by your color. White receives 7 extra points.
Two consecutive passes end the game. A point is written as column a to i from left to right, then row a to i from top to bottom.
History to undo, newest first (X restores Black, O White, . empty): .gb.
Black stones (1): gb
White stones (0): none
Every other intersection is empty.
Black played gb. White to play.
As the player to move, explain in English what you want to achieve on this turn and why.&lt;|im_end|&gt;
&lt;|im_start|&gt;assistant
&lt;think&gt;

&lt;/think&gt;

Reason:</pre>
<pre>
- On this turn you are White on a 9×9 board, and the game history shows **Black played "gb" (the right‑top corner)**. That already ends in an immediate tie because every point is occupied by Black's stones. With no moves left, the position will naturally settle to a draw or be forced to move again if the system allows extra turns; but from a tactical standpoint, it's just finished play here.
- Since I am White now, my objective is simply to leave the resulting position where we can play for victory later—whatever that strategy works out to—for the remainder of the game. There's nothing active waiting for me yet besides finishing what we've already won: the stone at gb is black, so whatever tactic or pattern unfolds afterward must allow us (in white) to win from there.</pre>

Winning reply · Black · 76.61% prior probability of pass · 16/16 visits · mean return +1.000 for the mover.

**Black before passing · 117 generated tokens**

<pre>&lt;|im_start|&gt;user
You are playing the board game Go (Weiqi) as Black on a 9x9 board.
Score one point per stone and per empty point surrounded by your color. White receives 7 extra points.
Two consecutive passes end the game. A point is written as column a to i from left to right, then row a to i from top to bottom.
History to undo, newest first (X restores Black, O White, . empty): pass / .gb.
Black stones (1): gb
White stones (0): none
Every other intersection is empty.
White passed. Black to play.
As the player to move, explain in English what you want to achieve on this turn and why.&lt;|im_end|&gt;
&lt;|im_start|&gt;assistant
&lt;think&gt;

&lt;/think&gt;

Reason:</pre>
<pre>
This is the only move available after White has passed. Black wants to win, so it's a game of force. With 4 empty points and a strong shape centered at gb (which includes Black's main body and potential forks), playing in the center usually gives maximum flexibility over time, making it a likely choice given that White passes on their own move rather than taking corners or edges where they have fewer immediate tactical threats but also fewer control options. The core idea is to use the central square for long-range influence while holding key points under pressure until a counter-offensive arises.</pre>

**E3 → J4 → pass → pass · White won by 7**

Qwen says it is Black. The prompt and rules both say White is to move.

First pass · Black · 7.28% prior probability of pass · 1/16 visits · mean return -0.572 for the mover.

**Black before passing · 151 generated tokens**

<pre>&lt;|im_start|&gt;user
You are playing the board game Go (Weiqi) as Black on a 9x9 board.
Score one point per stone and per empty point surrounded by your color. White receives 7 extra points.
Two consecutive passes end the game. A point is written as column a to i from left to right, then row a to i from top to bottom.
History to undo, newest first (X restores Black, O White, . empty): .if / .eg.
Black stones (1): eg
White stones (1): if
Every other intersection is empty.
White played if. Black to play.
As the player to move, explain in English what you want to achieve on this turn and why.&lt;|im_end|&gt;
&lt;|im_start|&gt;assistant
&lt;think&gt;

&lt;/think&gt;

Reason:</pre>
<pre> I want to avoid a draw by forcing White's king to pass through two consecutive passes, which would end the game immediately and result in an equal score.

As Black wants to win this turn, my strategy is to **capture** White's stone with an illegal jump (a four-point move), thereby gaining Black's entire territory worth of points. By doing so, I will have created exactly one point for black that satisfies the "consecutive passes" rule before White's king receives punishment.

My next step will be to make an aggressive, non-sightable jump that places your own core at the bottom-right corner (row 8, column 3) or another extreme corner, ensuring immediate dominance once the opponent loses both stones to me.</pre>

Winning reply · White · 99.17% prior probability of pass · 16/16 visits · mean return +1.000 for the mover.

**White before passing · 191 generated tokens**

<pre>&lt;|im_start|&gt;user
You are playing the board game Go (Weiqi) as White on a 9x9 board.
Score one point per stone and per empty point surrounded by your color. White receives 7 extra points.
Two consecutive passes end the game. A point is written as column a to i from left to right, then row a to i from top to bottom.
History to undo, newest first (X restores Black, O White, . empty): pass / .if / .eg.
Black stones (1): eg
White stones (1): if
Every other intersection is empty.
Black passed. White to play.
As the player to move, explain in English what you want to achieve on this turn and why.&lt;|im_end|&gt;
&lt;|im_start|&gt;assistant
&lt;think&gt;

&lt;/think&gt;

Reason:</pre>
<pre>

- We are Black now, so I will place a stone to counter White's influence.
- Since every other intersection is empty, any 9×9 configuration is possible: the only way to win in Go is to surround enough stones with their own territory and avoid being "sacrificed" for white points (e.g., not leaving isolated groups or placing two adjacent ones).
- A sensible strategy for Black today would be to place several stones on one side of the board—perhaps around corners or near an edge—to limit white's ability to control many intersections, while still maintaining a solid base.
- Avoiding a draw-by-drawing line or giving white immediate access to many points by simply passing would also be good if needed.&#32;&#32;
In short: build enough density to outsmart white through terrain shape rather than relying solely on number, because here it comes down to winning areas, not just getting too far from each other.</pre>
