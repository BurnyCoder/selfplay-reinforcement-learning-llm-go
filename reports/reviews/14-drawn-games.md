# Why do these self-play games end in draws?

**Development follow-up · 27 December 2026.** This question arose after the [published six-block sample](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/tree/093019561303033d897a8b1c9c6af57ebfddf43c/runs/dev-pilot-post-A-02) showed a higher share of draws and more frequent passes per move in the latest block than the first. The [outcome comparison](../experiments/dev-pilot-post-A-02/values.md) already included per-block win and draw counts, board uniqueness and second-pass choices. The [original preregistration](../preregistration.md) remains unchanged. This check affects no training position, reward, budget, opponent or confirmatory decision.

## Question specified before decomposing the scores

Can a game tie simply because Black has placed enough extra stones to offset White's starting compensation? Under [strict Tromp–Taylor scoring](https://tromp.github.io/go.html) two passes end the game. Count all stones as they stand and every empty point connected through empty points to only one color. Deduct White's compensation, called komi, from Black's lead. No one removes groups judged dead after play. [GoBench](https://rolandgao.com/papers/gobench/gobench.pdf#page=3) uses this convention. Other work on passing uses different scoring details. For instance, [Wang et al., Appendix A](https://arxiv.org/pdf/2211.00241v4#page=14) describe extra handling for groups that remain alive even if their owner passes. Our question concerns the actual scores of one self-play system.

**Prediction.** Among all drawn games in blocks 8 through 16 of `dev-pilot-post-A-02`, a strict majority will have both of the following properties.

* Neither side lost a stone during play, including self-capture.
* Neither side scored an empty point at the end.

In each such game Black must have placed exactly seven more stones than White. We count each drawn game once and pool the draws across the specified blocks. Half or fewer meeting both conditions contradicts the prediction. With no draws it is unassessable. With incomplete blocks report counts only. There is no significance test. All observations belong to one evolving development run. Even a correct prediction would provide no independent evidence of stronger play.

Blocks 1 through 6 motivated the question. Block 7 was in progress when we wrote this plan, so it joins the descriptive sample. The later blocks use the same evolving weights. The time split separates what was visible from a prediction made in advance. It does not create independent replications. Preserve blocks regardless of whether they contain any draws. Use all saved games before training subsampling. Separately count sampled positions whose value target is a draw, using the [recorded training position identifiers](../../src/go_study/rollout.py).

## Score identity and cross-checks

For color $c$ let $m_c$ count turns, $p_c$ passes, $r_c$ stones removed and $e_c$ empty points awarded. Starting from the empty board, the final stone count is $m_c-p_c-r_c$. The final Black margin under the [project rules](../../src/go_study/go.py) is therefore

$$M=(m_B-m_W)+(p_W-p_B)+(r_W-r_B)+(e_B-e_W)-K.$$

Black moves first, so $m_B-m_W$ is either zero or one. Passes do not receive points. A pass uses a turn without adding a stone. On the [chosen board](../runs.md#board-and-training-volume), $K=7$. If neither side loses stones or scores empty points, a draw requires $m_B-m_W+p_W-p_B=7$. An equal number of removals or an equal number of awarded empty points for both sides can cancel out. Such a game fails the stricter two conditions above.

Reconstruct the components from the moves and terminal board. Check that the signed sum matches both the saved margin and a separate [sgfmill](https://mjw.woodcraft.me.uk/sgfmill/doc/1.1.1/boards.html) replay. Report the two conditions separately, their intersection, and the number of unawarded empty points in drawn games. For examples take the first draw of each kind in block and game order. Keep the signed components and complete move histories. A score decomposition cannot reveal intent, guarantee that a different continuation would win, or distinguish independent skill from adaptation to a particular opponent. The [paired matches](../preregistration.md#matches-and-leakage) address playing strength.

[Original timestamped prediction](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/1b31835c1dc4ae3f3fe85c7171afd87413430037/reports/reviews/14-drawn-games.md) · [Verification](../../docs/audit.md#drawn-games) · [Interactive counts](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#drawReplay)

![First drawn game of each kind with separate scores for Black and White](../../docs/assets/draws.png)

<!-- begin totals -->
## Recorded results

Across the post-trained pilot blocks, 675 of 765 drawn games ended without a stone removed or a point of empty territory awarded. The separate prediction for blocks 8–16 is **supported** (519 qualifying draws among 527 observed in that window).

| Block | Games | Moves | Passes B / W | Draws | No removals | No awarded empties | Both | Mean unclaimed per draw | Zero targets / selected |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 4,258 | 149 / 154 | 1 | 0 | 0 | 0 | 4.00 | 58 / 3,072 |
| 2 | 48 | 4,386 | 224 / 318 | 19 | 0 | 0 | 0 | 9.79 | 1,180 / 3,072 |
| 3 | 48 | 3,467 | 148 / 326 | 16 | 4 | 2 | 1 | 18.50 | 1,040 / 3,072 |
| 4 | 64 | 3,140 | 152 / 481 | 28 | 23 | 8 | 8 | 39.36 | 1,387 / 3,072 |
| 5 | 96 | 3,179 | 141 / 647 | 48 | 48 | 33 | 33 | 52.62 | 1,699 / 3,072 |
| 6 | 112 | 3,235 | 113 / 713 | 68 | 68 | 59 | 59 | 58.59 | 1,946 / 3,072 |
| 7 | 128 | 3,334 | 134 / 1037 | 58 | 58 | 55 | 55 | 64.03 | 1,335 / 3,072 |
| 8 | 128 | 3,265 | 128 / 943 | 42 | 42 | 40 | 40 | 63.43 | 1,008 / 3,072 |
| 9 | 128 | 3,081 | 128 / 900 | 41 | 41 | 41 | 41 | 65.07 | 980 / 3,072 |
| 10 | 128 | 3,148 | 128 / 942 | 44 | 44 | 42 | 42 | 65.27 | 1,020 / 3,072 |
| 11 | 128 | 3,098 | 128 / 911 | 52 | 52 | 52 | 52 | 65.27 | 1,227 / 3,072 |
| 12 | 128 | 3,089 | 128 / 933 | 70 | 70 | 69 | 69 | 65.23 | 1,656 / 3,072 |
| 13 | 128 | 3,156 | 128 / 932 | 70 | 70 | 70 | 70 | 65.11 | 1,621 / 3,072 |
| 14 | 144 | 3,408 | 144 / 1003 | 76 | 76 | 76 | 76 | 65.34 | 1,623 / 3,072 |
| 15 | 144 | 3,406 | 145 / 984 | 54 | 54 | 52 | 52 | 65.33 | 1,155 / 3,072 |
| 16 | 144 | 3,405 | 144 / 1018 | 78 | 78 | 77 | 77 | 65.59 | 1,638 / 3,072 |

Passes include the final two and cover all games. The next four counts and mean concern draws. Each selected move from a draw has value target zero. The last column counts positions, so games with more moves can contribute more labels.

[Counts and example histories](../../results/checks/pilot-draws.json) · [Replay code](../../src/go_study/draw_scores.py)

### Example game with at least one removal or awarded point

`dev-pilot-post-A-02/b01/g0000031`. Black plays first. The moves alternate, including passes. F9 D4 H9 J8 B7 J9 G6 F5 G2 H5 J4 F8 E3 E7 D7 E4 H3 F7 B3 F2 G8 B5 D8 B1 A8 E2 E5 F4 A3 C3 D9 F6 G7 C5 C8 H8 A6 B8 D6 pass G3 D2 J3 H1 C1 A5 B9 H4 J2 B2 A7 C4 G1 G5 E6 A1 F3 G4 A4 G9 F1 J6 H9 E9 H7 D3 D5 J1 G9 C6 E8 C2 J5 J7 E9 B6 H2 B4 pass J1 D1 H6 pass pass

### Example game with both conditions

`dev-pilot-post-A-02/b03/g0000028`. Black plays first. The moves alternate, including passes. A5 F4 A6 C4 J1 H1 B1 F1 J4 C9 H4 C2 B2 F7 B3 B9 H9 B5 A2 H6 D4 F2 H5 D1 F8 B7 G4 D6 G5 A3 G1 F5 G3 C6 A7 D9 E2 J5 E7 G8 H3 pass D2 D8 G9 A8 A1 G7 F3 E9 B4 pass J3 pass D7 A9 E4 pass C1 pass G6 pass G2 pass pass

The [silent video](../../docs/assets/draw.webm) shows `dev-pilot-post-A-02/b03/g0000028`. The marker follows the latest placement. Black places 32 stones and passes once. White places 25 stones and passes 7 times. No stones leave the board. The last two turns are passes. All 24 empty points are neutral. White receives 7 points of komi, so both sides finish on 32 and each receives reward zero.
<!-- end totals -->
