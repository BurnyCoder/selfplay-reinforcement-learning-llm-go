# Can a search choose a move it has proved loses?

## Status and scope

The [earlier pilot](../experiments/uniform-opponent/experiment.md) supplied the question and its one recorded example of an optional, immediately losing second pass by trained Qwen under search against a uniform opponent. That selection is post hoc. The additional match diagnostics below were specified during the second block of the probability player, before starting its evaluation or the numeric experiment. These diagnostics cannot change the [decision rule](../language-protocol.md), open the reserve, train a model or change an action. A successful alternative exploration step in [the earlier comparison](50-uniform.md) left the final visit ranking unknown.

## Calculation

In the [new selector](../../src/go_study/hu_mcts.py) adapted from [Hu](https://github.com/michaelnny/alpha_zero/blob/41ec8d65b3db3ef94949e006f25475c0a4624bb0/alpha_zero/core/mcts_v2.py#L56-L175), a simulation follows a score combining the mean return and a prior bonus. The [played move](../../src/go_study/az_search.py) in a match is a maximum of **visit counts**. These two rankings need not agree. Compare the [AlphaZero methods](https://jeromehubert.ovh/Go/Text/AlphaGo/alphazero_preprint-7Dec2018.pdf#page=17) and [supplementary pseudocode](https://gist.github.com/sbodenstein/e4027feb52d1da5e90f23828d77774d1). Our implementation does not automatically discard an action after discovering a terminal loss. It preserves exact terminal results and uses zero for an untried edge.

Consider an evaluation root with at least as many legal actions as the search budget $B$. Suppose a pass ends the game in defeat. After the first pass visit, its signed mean is exactly $-1$. Just before any later simulation, the number of root visits $N$ is less than $B$, so at least one action remains untried with a nonnegative score. For pass to be selected again with $r$ prior pass visits and pass prior $p$, its score must therefore satisfy

$$
-1 + C(N)p\sqrt{N}/(1+r) \ge 0,
\qquad C(N) = c_\mathrm{init}+\log(1+(N+1)/c_\mathrm{base}).
$$

The quantity $C(N)\sqrt{N}$ is nondecreasing. After this traversal the new pass count $1+r$ cannot exceed $C(B-1)p\sqrt{B-1}$. The first visit is unrestricted. A conservative integer bound is

$$
\max\left(1,\left\lfloor C(B-1)p\sqrt{B-1}\right\rfloor\right).
$$

We check it with a small rounding allowance and the [configured constants](../../protocol/language.toml). The calculation only applies to a known terminal loss, with raw signed returns, with enough distinct actions and with the evaluation prior. It does not apply to a first pass, the earlier normalized scores, or an arbitrary crowded board. The actual probability player may assign a very different pass prior.

## Controlled simulation

Replay the [stored pilot board, prior, root value and tie seed](../../results/checks/uniform-opponent.json) with the signed search rule. Hold the full move distribution at the root fixed. At newly explored nonterminal leaves, supply equal legal priors and constant synthetic values for Black of loss, draw or win, converted to the player to move. All terminal values use [the rules](https://tromp.github.io/go.html) throughout. The three conditions are deliberately artificial controls. There are no model calls. The generated [results table](../experiments/uniform-opponent/experiment.md#would-signed-search-prevent-every-losing-pass) reports the visit limit, actual simulated counts and choice. If simulated estimates are unfavorable to every alternative, even this limited number of visits to a known loss can exceed the visit count for any single placement. No claim follows about which placement would actually win.

## Planned descriptive comparisons

For each [completed panel](../../src/go_study/az_match.py) replay both actors after the fixed opening. Keep the primary and any reserve separate. Include the uniform bot on its own actual turns in each pair of checkpoint comparisons. On turns with at least one placement, count passes, sum the uniform pass probabilities on the same legal sets, and check the area margin including komi and legal captures before each pass. Use the same [counting code](../../src/go_study/uniform_audit.py) as for the old pilot. Record forced passes separately. A uniform action has probability $1/|A(s)|$ of passing, since pass is one legal action. Summing these probabilities uses linearity of expectation on the fixed positions. This is not a prediction of which positions a random policy would reach.

On turns immediately following a pass, record available wins by passing, wins realized, and losing second passes. For searched roles, also count winning passes left unexplored and second-pass defeats in which another move tied the visit count. This separates failure to visit from a tie or a different preference. Keep every game regardless of the diagnostic. Margins on a nonterminal board can be misleading. A legal capture may be a mistake. Distributions of positions can differ after the opening, colors are paired and moves within games are correlated. Never interpret a large turn count as that many independent trials or these observations as a training effect across seeds.

[Checks and simulation](../../src/go_study/az_passes.py) · [Unit tests](../../tests/test_az_passes.py) · [Manuscript tests](../../tests/test_az_plots.py). Run `uv run --no-sync go-study report` to reproduce the simulation and render all available match tables. The verification command in the [reproduction guide](../../docs/reproduce.md) replays each game and checks the resulting counts against the published raw records.
