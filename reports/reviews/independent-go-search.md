# Independent review of the Go referee, search and rewards

29 December 2026 · [Source evaluated](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/tree/9d94b7c345068c8229ecbbdb3051c63c0d796c83) · CPU only

**Verdict.** The archived scores support claims about the games as played. Every listed game ended on its first pair of consecutive passes. Independent replay agreed on all recorded margins, winners and match points. Every visited second pass at a searched Qwen root received the correct signed value. The search can still choose an immediate loss. This limits what the visit targets teach and what one can infer about playing strength from fitting them.

## Test of the referee and the records

The [independent test](../../tests/test_independent_go.py) uses [sgfmill](https://mjw.woodcraft.me.uk/sgfmill/doc/1.1.1/boards.html) to try **every empty point** at each prefix, including openings and opponent turns. It checks the resulting board against all previous board colorings without reference to the next player. This implements positional superko. Pass remains legal until the game ends. It compares all legal moves with [the production referee](../../src/go_study/go.py), checks the stones after each played move, and independently subtracts [the specified komi](../../protocol/study.toml) once from Black's area margin.

This uses [Tromp–Taylor rules 5–10 and comments 1 and 10](https://tromp.github.io/go.html). The opponent's surrounded groups disappear before any self-capture. All stones remaining after two passes count as they stand. An empty region touching both colors adds zero to the difference. The test shares sgfmill with the project's final score check. Its enumeration of all alternative placements is independent of the bitboard logic.

<!-- begin archive-counts -->
| Archive | Games | Plies | Searched | Direct | Visited second pass | Played known loss |
|---|---:|---:|---:|---:|---:|---:|
| [dev-pilot-post-A-02](../../results/runs/dev-pilot-post-A-02.json) | 1,728 | 54,055 | 54,055 | 0 | 3,565 | 325 |
| [dev-control-base-A-03](../../results/runs/dev-control-base-A-03.json) | 32 | 6,498 | 6,498 | 0 | 54 | 2 |
| [dev-timing9-post-A-01](../../results/runs/dev-timing9-post-A-01.json) | 48 | 5,321 | 5,321 | 0 | 236 | 10 |
| [dev-language-post-L-plain-02](../../results/checks/dev-language-post-L-plain-02-first.json) | 16 | 284 | 284 | 0 | 41 | 4 |
| [head-to-head](../../results/checks/head-to-head.json) | 64 | 2,826 | 1,190 | 1,188 | 36 | 8 |
| [matches](../../results/runs/dev-pilot-post-A-02.json) | 192 | 19,981 | 4,780 | 4,497 | 51 | 2 |
| [dev-match-base](../../results/challenges/dev-match-base.json) | 64 | 32,948 | 8,126 | 24,374 | 41 | 0 |
| **Total** | 2,144 | 121,913 | 80,254 | 30,059 | 4,024 | 351 |
<!-- end archive-counts -->

Each ply is one turn, including fixed opening moves. Searched and direct counts include only the neural players. A visited second pass counts a root once if search examined a terminal pass, even when the player chose something else. The last column counts the subset where the mover played that pass, lost, and had at least one legal placement. It excludes forced and direct passes. These are counts of recorded decisions. Positions in one game and games from the same actor are dependent. The columns do not estimate the effect of replacing a pass with a placement.

The [source counts](../../results/checks/independent-go.json) split these losses by the rule for choosing moves. `sampled_known_loss` counts moves drawn in proportion to visit counts. `greedy_known_loss` counts moves chosen by the maximum-visit rule. A separate count, `max_visits_known_loss`, includes every pass tied for or holding the most visits under either rule. Even a sampled move can have the most visits. The classifier uses [the numerical tree’s sampling rule](../../src/go_study/search.py) and [the language player’s opening cutoff](../../src/go_study/az_search.py).

## Why a known loss can still be played

Let the Black margin be $m$ and the mover's color be $c$, with Black positive and White negative. A second pass yields $c\,\mathrm{sign}(m)$ to this mover. The [self-play label](../../src/go_study/rollout.py) uses the sign of the finished game in the same orientation. The [numerical tree](../../src/go_study/search.py) negates a child value before updating each edge. The [language tree](../../src/go_study/az_search.py) stores a child's own perspective and negates it for the parent's selection and reporting. That agrees with [Hu's selection and backup](https://github.com/michaelnny/alpha_zero/blob/41ec8d65b3db3ef94949e006f25475c0a4624bb0/alpha_zero/core/mcts_v2.py#L130-L212).

- **Numerical player.** The [Mctx normalization](https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/qtransforms.py#L49-L78) maps the lowest visited value and all unvisited actions to zero. A losing pass can therefore compete on its prior alone. [The archived uniform-opponent case](../../results/checks/uniform-opponent.json) illustrates the distinction between the raw return and the selection score. The Gumbel condition uses [sequential halving](https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/seq_halving.py#L32-L64) and [prior-weighted completion](https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/qtransforms.py#L80-L177) with a [study-specific scale](../../protocol/study.toml). The synthetic sign check covers Gumbel. The archived training blocks in this review used other searches.
- **Language player.** The [local Hu adaptation](../../src/go_study/hu_mcts.py) keeps signed returns. A high prior can still give pass more visits than any individual placement. In the [selected late cases](../../results/checks/language-late-passes.json), the winning pass in one position received no visits. In another the losing pass led all placements by visits while every tried placement had a higher estimated return. Those alternatives were estimates. Only the terminal pass had a proved outcome. These post hoc examples fall outside the complete block archives in the table.
- **Training implication.** The [language protocol](../language-protocol.md) trains against visit fractions even when those visits promote a known loss. The [conditional intervention](../terminal-protocol.md) changes both the policy targets and the sampling distribution. Its [projection](../../results/checks/terminal-projection.json) demonstrates how labels would change. A first pass that permits a winning reply loses against best play, but a fallible opponent can miss the reply. Dropping such a pass cannot establish that any other move wins.

[Silver et al., Eq. 1 and Methods](https://arxiv.org/pdf/1712.01815) give the policy and value terms, legal masking and visit-based play. The project adapts these to pretrained Qwen, a smaller board, a short search and AdamW. It retains the Go paper's per-action Dirichlet parameter on a board with fewer legal actions, so the total concentration is smaller at the empty root. Compared with [Hu's driver](https://github.com/michaelnny/alpha_zero/blob/41ec8d65b3db3ef94949e006f25475c0a4624bb0/alpha_zero/core/mcts_v2.py#L322-L411), the local language tree starts each root at zero, uses the prior to break the initial tie, draws noise only on legal actions, and allows early passes. These are material design choices for a short search. A comparison between the numerical and language players changes several factors at once.

## What this rules out and what remains open

The observed endings give no evidence of extra reward for passing, a point-scoring error, or a reversed terminal sign. [The referee](../../src/go_study/go.py) and [target construction](../../src/go_study/rollout.py) give the model no way to award itself points through its prose. Winning by exploiting an opponent's premature passes is legal. Success against such an opponent alone cannot establish general Go strength. A falling training loss can reflect reproducing mistaken visit targets.

The [UCT opponent](../../src/go_study/uct.cpp) uses the [OpenSpiel exploration formula](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/python/algorithms/mcts.py#L117-L128) with a shuffled order for unvisited actions and uniform legal rollouts. [KataGo queries](../../src/go_study/katago.py) pass the history, explicit komi and [Tromp–Taylor rules](https://github.com/lightvector/KataGo/blob/v1.19.0/cpp/game/rules.cpp#L344-L353). Recommendation order and [edge visits](https://github.com/lightvector/KataGo/blob/v1.19.0/docs/Analysis_Engine.md#L220-L250) have different meanings. The replay verifies the legality and scoring of these games. It does not rerun these opponents, regenerate network predictions, rederive all internal search paths or score unfinished games. No retraining is indicated by the referee checks.

## Reproduction

Use the [project environment](../../docs/reproduce.md) with development dependencies. Place the [archived run directories](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/tree/main/runs) under `results/local/` with the names used by [the script](../../tests/test_independent_go.py). The archived first language block must also be present. The script fails on missing files. Run with Python assertions enabled.

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
uv run --no-sync python -m pytest -q tests/test_independent_go.py
uv run --no-sync python tests/test_independent_go.py --record
uv run --no-sync go-study report
```

The tests check synthetic sign cases on both board sizes and reject incomplete or overlong histories. The archive replay checks legal masks, visit budgets, visit targets, chosen action support, and maximum-visit or direct decisions where applicable. It prints each archive’s counts. With `--record`, it also writes [the counts, totals and SHA-256 hashes of the input files](../../results/checks/independent-go.json) after all checks pass. The report command refreshes the table from that file. These checks use no models and do not resume any worker.
