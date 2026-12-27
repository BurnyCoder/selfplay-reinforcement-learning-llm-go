# Review of self-play prediction errors and terminating passes

**27 December 2026.** The [analysis timeline](10-development-values.md) separates the exploratory prediction question, a follow-up prompted by the draw rate, and the later decision to count each game only once. The [live evidence table](../experiments/dev-pilot-post-A-02/values.md) will include further completed blocks. The tests below concern the validity of these diagnostics. None is an efficacy test.

## What does search actually predict?

The raw estimate used here is the [prediction at the root before traversal](../../src/go_study/search.py). The PUCT score that selects actions includes a range transform and an exploration bonus. It has no direct interpretation as an outcome. The calculation instead uses the original signed edge means persisted in [the trajectory](../../src/go_study/rollout.py). Weighting each by the number of visits and adding the original prediction recovers the node mean. That identity follows by summing the [running mean updates](https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/search.py#L240-L266).

The [CPU checks](../../tests/test_value_check.py) recover that mean on a tree with multiple levels, include an actual drawn board, and distinguish equal game weighting from equal move weighting. Reversing the sign on alternate plies is essential. For an independent check of the first published comparison I instead expressed each estimate in Black's frame and compared with the sign of the final margin. The resulting block summaries agreed through floating-point rounding. The [early snapshot](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/e7329014542ecf08296666f299675c3d7583bcdd/results/checks/pilot-values.json) remains available.

## Are the games ending for the right reason?

The protocol does not penalize passes. It uses [Tromp–Taylor area scoring](https://tromp.github.io/go.html) after two consecutive passes with the specified komi. A draw can arise on a sparse board. Every completed game must pass the [sgfmill area-score check](../../src/go_study/go.py). The [ending audit](../../src/go_study/value_check.py) also checks every visited terminal root edge against the mover's outcome. I separately recomputed every hypothetical second pass in the initial comparison with sgfmill. That check included unvisited passes and agreed on the opportunities, actions and first winning decisions. A known terminal result must be signed for the player who acted. The [negative test](../../tests/test_value_check.py) flips that sign and requires rejection.

Taking the first winning second pass is an intervention on the recorded prefix. Any earlier missed chance can recur later, so counting all missed decisions would inflate the number of affected games. The [per-game table](../experiments/dev-pilot-post-A-02/values.md#count-each-game-once) separates wins merely delayed from games that would have ended with a different result. The first example in each block is always the earliest missed opportunity. The [viewer](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#valueReplay) shows what the actor actually saw. A player that never allows an opponent to pass when behind could change this entire distribution.

## What could still mislead us?

A lookahead can expose the true terminal score. Consequently, smaller error late in a game may reflect direct access to rules. The same issue can affect early moves following unusually early passes. Drawing more often makes zero a better predictor. Winning disproportionately often as one color can make the fitted color reference look strong. That reference uses information unavailable to the actor. A search that beats both references on its own trajectories need not beat another player.

The same weights play both sides. A counterfactual reversal cannot count as a net self-play match gain. A fresh match against fixed opponents remains necessary. The planned pilot match check changes only the Qwen player's terminal decisions and is separate from all registered match scores. The [restart](08-recovery.md) also precludes claiming bit-exact reproduction of the trajectory under a fresh training run.

A [later literature check](../literature-review.md#follow-up-on-passing--27-december-2026) found a related decision rule in scripted Go players. It also explains why the replay only tests the reply to a pass.

## Reproducibility

The [test inventory](../../results/checks/value-tests.json) includes the outcome fixtures and browser checks. The [public file selection](../../src/go_study/publication.py) accepts only the completed blocks bound to the published digests. Both the provisional and complete archives can be verified [without a GPU](../../docs/audit.md#outcome-predictions-and-second-passes). No live training log, uncommitted block or local recovery snapshot is required.
