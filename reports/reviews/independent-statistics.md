# Independent review of the Go match evidence

**29 December 2026 · [Reviewed revision](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/tree/9d94b7c345068c8229ecbbdb3051c63c0d796c83).** The archived numerical players both scored fewer points than their own starting weights in both modes. The fixed opponents gave the post-trained pilot a floor score on the primary panel before and after training. The results support those narrow statements. They leave the language player's strength and the registered claim about improvement across training seeds unresolved.

## What was tested

- **Original confirmatory hypothesis — pending.** The [registration](../preregistration.md#decision-and-uncertainty), [settings](../../protocol/study.toml) and [assignments](../../protocol/jobs.csv) match the [original tag](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/tree/preregistration-v1) in Git. Neither development player belongs to that seed sample. The [results](../../results/study.json) correctly leave both arms without a confidence interval or p-value.
- **Language player — pending.** The [amendments](../amendments.md) reflect choices made after seeing earlier development outcomes. Under the [language protocol](../language-protocol.md#training-and-evaluation-commitments), the trained player must win an outright majority against its start and repeat that majority on reserved openings. A draw gains half a point for reporting and contributes no win to advancement. [The evaluator](../../src/go_study/az_match.py) applies that rule. The [pause record](../../results/checks/language-postponed.json) describes training, without an evaluation result. Neither an optimizer step nor a winning move against itself is a strength test. The [conditional](../terminal-protocol.md) and [written-score](../numeric-protocol.md) hypotheses remain untested.
- **Numerical pilots — negative head-to-head results.** The [post-trained comparison](../../results/checks/head-to-head.json) and [Base comparison](../../results/challenges/dev-match-base.json) use separate openings, starting weights, seeds and amounts of training. Their results cannot identify the effect of choosing Base over post-trained Qwen. Search minus direct changes the play of **both** checkpoints. A positive difference measures relative performance under those two match conditions. It cannot isolate the effect of enabling search on the trained player alone.

## Independent reconstruction

Run `uv run --no-sync python -m go_study.independent_statistics` with the [public dataset's run files](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/tree/main/runs) in `results/local/<run>/`. The [standalone calculation](../../src/go_study/independent_statistics.py) needs the numbered game archives in `blocks/`, plus `matches.jsonl.zst` and `head-to-head.jsonl.zst` for [post-trained Qwen](../../results/runs/dev-pilot-post-A-02.json) and `dev-match-base.jsonl.zst` for [Base](../../results/runs/dev-control-base-A-03.json). By default it checks this snapshot. Appending `--write` replaces only the computed block below. It runs on CPU and does not import the experiment's scoring code or load any model.

The script checks file hashes, replays moves with [sgfmill](https://mjw.woodcraft.me.uk/sgfmill/doc/1.1.1/boards.html), enforces positional superko on placements, requires consecutive terminal passes and subtracts komi from Black's area margin. The project also uses sgfmill as a cross-check, so the two checks share a library dependency. Scores are oriented to the trained player in checkpoint matches and to Qwen against bots. W/D/L means wins, draws and losses. PUCT denotes the searched mode. The reported ranges are central percentiles of resampled opening scores. The unit pp means percentage points.

<!-- computed -->

```text
Registered jobs 180, evaluated 0. Minimum gain 13 points over 256 games per seed.
Design cutoff 13/18, tail 0.048126221, power at 0.8 0.867083666.
dev-pilot-post-A-02 puct W/D/L [0, 0, 32], point rate 0.0%, range [0.0, 0.0]%
dev-pilot-post-A-02 direct W/D/L [1, 1, 30], point rate 4.6875%, range [0.0, 9.375]%
Search minus direct -4.6875 pp, range [-9.375, 0.0] pp
puct start rates (%) [0.0, 0.0, 12.5, 0.0, 0.0, 0.0], primary 0.0%
puct final rates (%) [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], primary 0.0%
direct start rates (%) [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], primary 0.0%
direct final rates (%) [0.0, 0.0, 12.5, 0.0, 0.0, 0.0], primary 0.0%
Fixed games 192, opponent order ['tactical', 'uct', 'uniform', 'eye', 'kata8', 'kata64'].
dev-pilot-post-A-02 training games 1728, distinct opening families 20, overlaps 0.
dev-control-base-A-03 puct W/D/L [11, 0, 21], point rate 34.375%, range [21.875, 46.875]%
dev-control-base-A-03 direct W/D/L [1, 0, 31], point rate 3.125%, range [0.0, 9.375]%
Search minus direct 31.25 pp, range [18.75, 46.875] pp
dev-control-base-A-03 training games 32, distinct opening families 16, overlaps 0.
All matches checked 320
```

<!-- computed -->

## Statistical assessment

**The cutoff calculation checks out.** The original endpoint is a threshold on the change in direct-play points against tactical and classical search opponents. A success is the smallest half-point gain reaching the registered percentage threshold or any larger gain. The [analysis](../../src/go_study/analysis.py) uses the one-sided [exact binomial test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html) once, at completion, and reports a separate two-sided exact interval. The design tail above sums binomial probabilities from the cutoff through the planned seed count under equal odds. Power uses the same rejection region at the specified alternative. Neither number is an observed test result. The binomial model assumes independent, identically distributed seed outcomes conditional on the fixed panel. Sampling a small subset of distinct seed identifiers without replacement approximates independent sampling from the large seed pool.

**The ranges measure sensitivity to the observed openings.** For each depth, enumerate all ordered resamples of the opening pairs with replacement, then combine the resulting distributions across depths. Keep both colors together and subtract the two modes within the same opening before resampling their difference. This independently reproduces the [post-trained](../experiments/head-to-head/experiment.md#sensitivity-to-the-opening-sample) and [Base](../experiments/dev-match-base/experiment.md#sensitivity-to-the-opening-sample) ranges. See [paired percentile resampling](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) and [stratified resampling](https://stat.ethz.ch/R-manual/R-devel/library/boot/html/boot.html). A constant range after losing every game reflects the lack of variation in this sample. It cannot establish a zero population win probability. The fixed pilot panel has only one opening at each depth. A within-depth bootstrap there would always return the observed score.

**Leakage checks have limits.** The replay compared every evaluation opening's colored stones and side to move against all corresponding self-play game histories, allowing transpositions, rotations and reflections. No full endpoint matched. Short prefixes do recur, as the [pilot](../../results/runs/dev-pilot-post-A-02.json) and the two head-to-head overlap records show. These checks cannot rule out pretraining exposure, shared positions later in evaluation games, or selection of methods in response to prior pilot performance. The same match seeds identify each paired assignment across modes. [KataGo records](../../src/go_study/katago.py) use those identifiers to label requests without controlling all internal randomness. KataGo affects only the expanded panel.

**The main limitation is independent replication.** Each completed numerical comparison uses one development seed. More turns, positions or colors within that run cannot estimate training-seed variation. Repeating a selected winner on fresh openings would check that checkpoint on a new panel. It would still leave training variability, hyperparameter sensitivity and the individual effects of the network, search and training targets unresolved. The [planned controlled comparisons](../comparisons.md) have no completed seed pairs. Treat retrospective diagnostics and follow-up screens as exploratory, retain failures, and keep the original endpoint and fixed stopping rule. See the [NeurIPS reporting guidance](https://neurips.cc/public/guides/PaperChecklist) and [Agarwal et al. on few-run RL evaluation](https://proceedings.neurips.cc/paper_files/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf).
