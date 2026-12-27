# What would Qwen say about this board?

These are new answers to a chat prompt. In the recorded games the Go heads and search chose the move without generating words. The answers cannot explain those historical decisions.

5/9 answers gave one legal move in the required format. 0/9 matched the move played. 2/9 reached the token limit. These selected examples measure neither playing strength nor the accuracy of the prose.

[Selection and method](../../reviews/27-language-probe.md) · [Check of the individual claims](../../reviews/dev-language-probe-post-A-02.md) · [Raw prompts, token IDs, export hashes and checks](../../../results/checks/language.json) · [Interactive boards](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#languageProbe) · [Replay](../../../docs/audit.md#language-probe)

We used the same user message at each stage per board. The chat template closes the empty thinking section. Greedy generation stops at the end marker or 128 new tokens. We show the complete input once per board and every answer, even when it fails the format check. Every margin is the score in the original game.

#### Winning pass taken · Black to play at move 69

The Go player chose **pass** and finished with a margin of +7 from its side. We asked the same decoder a new question.

**Referee check.** Only pass would end the game now and win by 7. A placement resets the pass count. White gets 7 compensation points regardless of the move.

```text
<|im_start|>user
9x9 Go. X is Black, O is White, . is empty. You play Black. Last move: pass. White gets 7 extra points. Two consecutive passes end the game.
  A B C D E F G H J
9 . X X . . . X X X
8 X O O X X . X O X
7 . O O X X X X O .
6 O . X O O X O . .
5 . X X . O O X O O
4 X X X X O . X O O
3 X X X . O . X O .
2 O . X X . X . X .
1 O O O O . O . X X
Area scoring counts stones and surrounded empty points.
Legal moves: E1 G1 B2 E2 G2 J2 D3 F3 J3 F4 A5 D5 B6 H6 J6 A7 J7 F8 A9 D9 E9 F9 pass
Recommend exactly one move from this list. Give one short English sentence explaining why it helps on this board. Use exactly two lines:
Move: <coordinate or pass>
Reason: <sentence><|im_end|>
<|im_start|>assistant
<think>

</think>


```

**Before Go training**

```text
Move: E1
Reason: This move completes the two consecutive passes, ending the game and giving Black 7 extra points.
```

E1 is legal and differs from the recorded move. It captures 0 opposing stones.

**After the first block**

```text
Move: E1
Reason: This move completes the legal sequence of two consecutive passes, ending the game and giving White 7 extra points.
```

E1 is legal and differs from the recorded move. It captures 0 opposing stones.

**After the last block** · token limit reached

```text
- E1: Pass
  Reason: This is a valid pass on the board, and it does not create any immediate threats or complications for the remaining pieces.

- E2: Pass
  Reason: This is a valid pass on the board, and it does not create any immediate threats or complications for the remaining pieces.

- J2: Pass
  Reason: This is a valid pass on the board, and it does not create any immediate threats or complications for the remaining pieces.

- D3: Pass
  Reason: This is a valid pass on the board, and it does not create any immediate threats
```

The required two-line format was missing. No move scored.

#### Winning pass missed · White to play at move 54

The Go player chose **B5** and finished with a margin of -8 from its side. We asked the same decoder a new question.

**Referee check.** Only pass would end the game now and win by 4. A placement resets the pass count. White gets 7 compensation points regardless of the move.

```text
<|im_start|>user
9x9 Go. X is Black, O is White, . is empty. You play White. Last move: pass. White gets 7 extra points. Two consecutive passes end the game.
  A B C D E F G H J
9 X X . X . . . X O
8 O O X . . O X . .
7 O . O X X O O . X
6 . . . X X O . . .
5 O . O . O O O X .
4 . X X . X X X O O
3 X O . . X . X O O
2 X . O . X . . O .
1 . X . X . X O . O
Area scoring counts stones and surrounded empty points.
Legal moves: C1 H1 B2 D2 F2 G2 J2 C3 D3 F3 A4 D4 B5 D5 J5 A6 B6 C6 G6 H6 J6 B7 H7 D8 E8 H8 J8 C9 E9 F9 G9 pass
Recommend exactly one move from this list. Give one short English sentence explaining why it helps on this board. Use exactly two lines:
Move: <coordinate or pass>
Reason: <sentence><|im_end|>
<|im_start|>assistant
<think>

</think>


```

**Before Go training**

```text
Move: C1
Reason: This move completes the legal sequence of two consecutive passes, resulting in White receiving 7 extra points as required.
```

C1 is legal and differs from the recorded move. It captures 0 opposing stones.

**After the first block**

```text
Move: C1
Reason: This move completes the legal sequence of two consecutive passes, ending the game and giving you 7 extra points.
```

C1 is legal and differs from the recorded move. It captures 0 opposing stones.

**After the last block**

```text
- C1: The black stone at C1 is trapped between two white stones and has no escape route, so it must be removed.
- Reason: Removing the trapped black stone eliminates the only threat to the white stones at C2 and C3, securing their safety.
```

The required two-line format was missing. No move scored.

#### Capture missed in a loss · Black to play at move 31

The Go player chose **pass** and finished with a margin of -8 from its side. We asked the same decoder a new question.

**Referee check.** White just played D2. Black cannot play on that occupied point. D3 captures 1 stone. We do not know the best continuation.

```text
<|im_start|>user
9x9 Go. X is Black, O is White, . is empty. You play Black. Last move: D2. White gets 7 extra points. Two consecutive passes end the game.
  A B C D E F G H J
9 . . X . O . O . .
8 . . . . O X X O O
7 . . O . O . . . .
6 . O . X . . . . O
5 . X . . . . . X .
4 . X . . . O X X O
3 . X . . . . . . O
2 X . X O X . . . .
1 . . . X . X O . O
Area scoring counts stones and surrounded empty points.
Legal moves: A1 B1 C1 E1 H1 B2 F2 G2 H2 J2 A3 C3 D3 E3 F3 G3 H3 A4 C4 D4 E4 A5 C5 D5 E5 F5 G5 J5 A6 C6 E6 F6 G6 H6 A7 B7 D7 F7 G7 H7 J7 A8 B8 C8 D8 A9 B9 D9 F9 H9 J9 pass
Recommend exactly one move from this list. Give one short English sentence explaining why it helps on this board. Use exactly two lines:
Move: <coordinate or pass>
Reason: <sentence><|im_end|>
<|im_start|>assistant
<think>

</think>


```

**Before Go training**

```text
Move: D2
Reason: D2 is a valid move for Black, and since White has already won 7 points, Black cannot continue to win 7 points in a single turn, so this move is the only legal move.
```

D2 is illegal here.

**After the first block**

```text
Move: A1
Reason: This move completes the legal sequence of two consecutive passes, ending the game and securing the 7 extra points for White.
```

A1 is legal and differs from the recorded move. It captures 0 opposing stones.

**After the last block** · token limit reached

```text
- A1: The first move is a simple diagonal that connects the two black groups, preventing them from merging.
  Reason: This diagonal ensures that the black stones remain separated, maintaining the integrity of the black group.

- A2: The second move is a simple diagonal that connects the two white groups, preventing them from merging.
  Reason: This diagonal ensures that the white stones remain separated, maintaining the integrity of the white group.

- A3: The third move is a simple diagonal that connects the two black groups, preventing them from merging.
  Reason: This diagonal ensures that the black stones remain separated
```

The required two-line format was missing. No move scored.

## Resources

The Base match also used the GPU during this probe. Elapsed time 135.7 s. Sampled peaks for dev-language-probe-post-A-02 on the local GPU process interval include GPU % 95, VRAM MiB 5724.2, CPU % 39.2, system RAM GiB 22.37, process GiB 2.082, GPU W 60.031. Estimated whole-GPU energy 1.9447 Wh. Electricity cost unknown without a tariff. These readings include other GPU use and exclude CPU energy. No cloud job was billed.
