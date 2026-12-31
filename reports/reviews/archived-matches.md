# Independent recount of the archived development matches

No registered Base A result is available. The cutoff is 13 of 18 independent training seeds. At that cutoff the null upper tail is 0.04812622 and the power at a success probability of 0.8 is 0.86708367. These are design calculations. There is no observed p-value or confidence interval. [Registered test](../preregistration.md#decision-and-uncertainty) · [Assignments](../../protocol/jobs.csv) · [Decision record](../../results/study.json) · [Exact binomial test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html)

## Trained checkpoint against its own start

Both players use [PUCT search](../standardized-methods-review.md#what-the-two-searches-teach-qwen) or both play directly. The first score column counts wins, draws and losses for the trained player. The last two columns show a retrospective check. Omit each opening length in turn (4, 6, 8, 10 moves respectively) and keep both colors for every remaining opening.

| Player | Mode | W/D/L | Wins after each omission | Games per omission |
|---|---|---:|---|---:|
| Post | puct | 0/0/32 | 0, 0, 0, 0 | 24 |
| Post | direct | 1/1/30 | 1, 1, 0, 1 | 24 |
| Base | puct | 11/0/21 | 5, 9, 11, 8 | 24 |
| Base | direct | 1/0/31 | 1, 1, 0, 1 | 24 |

Neither trained player won a searched majority, even after any one omission. The [Post comparison](../../results/checks/head-to-head.json) was exploratory. The [Base comparison](../../results/challenges/dev-match-base.json) did not qualify for the [reserved repeat](../runs.md#head-to-head-priority). The starting checkpoints, training volumes and openings differ. Reusing these games measures sensitivity to the openings. It cannot measure variation across training seeds.

## Post pilot against fixed opponents

The [fixed panel](../../results/runs/dev-pilot-post-A-02.json) scores a win as one point and a draw as half. The primary panel averages the tactical and classical search bots. The next adds uniform and eye-avoiding play. The largest averages both KataGo settings before counting that engine once. The two wins against uniform play were in different modes and at different checkpoints.

| Mode | Export | Uniform W/D/L | Primary | Four opponents | Five opponents |
|---|---|---:|---:|---:|---:|
| puct | start | 1/0/7 | 0% | 3.125% | 2.5% |
| puct | final | 0/0/8 | 0% | 0% | 0% |
| direct | start | 0/0/8 | 0% | 0% | 0% |
| direct | final | 1/0/7 | 0% | 3.125% | 2.5% |

## Exposure and verification limits

For each trained player's turn, reconstruct the [root prompt](../../src/go_study/go.py) and compare the entire string to every input in that run’s retained optimizer batches. Count turns with a match, including repeated turns. As a positive control, the same reconstruction recovered every selected prompt after the first move in the first training game of each run. Both Post rows use the same training examples.

This retrospective check excludes search leaves, related positions, discarded batches and language pretraining. It cannot establish that all sources of data leakage are absent.

| Player | Archive | Games | Training examples | Trained turns | Matching turns |
|---|---|---:|---:|---:|---:|
| Post | matches | 192 | 49,152 | 4,247 | 0 |
| Post | head-to-head | 64 | 49,152 | 1,183 | 0 |
| Base | dev-match-base | 64 | 3,072 | 16,255 | 0 |

The [recount](../../src/go_study/check_archived_matches.py) checks file hashes, unique pairings, colors and recorded match seeds. It replays every move with [sgfmill](https://mjw.woodcraft.me.uk/sgfmill/doc/1.1.1/boards.html), rejects repeated boards on placements, requires two closing passes and subtracts the [registered komi](../../protocol/study.toml) from Black’s [area margin](https://tromp.github.io/go.html). It checks the chosen moves against saved probabilities or visits. It cannot establish that the models emitted those vectors. [KataGo seeds](../../src/go_study/katago.py) label queries and do not control the engine’s internal randomness.

Use the [CPU setup](../../docs/audit.md#independent-scientific-review). Place the compressed match and update files and `blocks/01.jsonl.zst` under `results/local/RUN_ID/` from the [Post](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/tree/main/runs/dev-pilot-post-A-02) and [Base](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/tree/main/runs/dev-control-base-A-03) archives. Run `uv run --no-sync python -m go_study.check_archived_matches` to print this review from the records. No player or engine runs.
