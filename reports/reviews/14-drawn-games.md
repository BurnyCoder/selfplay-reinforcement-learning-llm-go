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
Awaiting verification of the game records.
<!-- end totals -->
