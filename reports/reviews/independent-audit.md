# Independent scientific review of the Qwen Go experiments

29 December 2026 · [Pre-audit revision](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/tree/9d94b7c345068c8229ecbbdb3051c63c0d796c83) · [Study evidence](../../results/study.json) · [Reproduction](../../docs/reproduce.md)

**Recommendation.** Retain the negative pilot results. The experiments support a report on how these particular players behaved. A paper claiming that self-play generally improves or degrades Qwen's playing strength would require new evidence. No completed result reviewed here requires retraining because of an identified architecture, scoring or loss error.

## What survives review

| Question | Decision | Evidence and limits |
|---|---|---|
| Does Base improve in direct play across independent training seeds? | Untested | [Protocol v1](../preregistration.md#decision-and-uncertainty) requires the full Base A sample, paired against fixed opponents. No registered seed has been evaluated. The [design calculation](independent-statistics.md) verifies the rejection rule. It supplies no observed p-value. |
| Did either numerical player beat its own start? | No, in the completed comparisons | Both scored fewer points in searched play and direct play. The [independent match analysis](independent-statistics.md) preserves draws, colors and the opening pairs. The budgets and openings differ between releases. |
| Did the post-trained pilot improve on the primary fixed opponents? | No observed gain | Both checkpoints lost every game against the tactical and classical players in the small [development panel](../experiments/dev-pilot-post-A-02/experiment.md#matched-evaluation). A floor score gives little information about relative strength. The changes against the uniform bot reverse direction between searched and direct play. |
| Did the English language player learn to play better? | Untested | The [first update block](../../results/checks/dev-language-post-L-plain-02-first.json) changed parameters. The [saved state](../../results/checks/language-postponed.json) stops before the end of self-play. There are no matched games against its own start or a random opponent. |
| Do proven pass targets or written scores help? | Untested | The [pass preview](../../results/checks/terminal-projection.json) checks the curriculum against saved positions. It combines new sampling weights with changed policy targets. The [digit protocol](../numeric-protocol.md) specifies a biased gradient estimator. Neither has a strength result. |

## Adversarial checks

<!-- begin counts -->
Independent replay covered **2,144 complete games** and 121,913 plies, including 320 match games. The [loss checks](independent-architecture.md) covered 902 retained optimizer steps and 57,728 training draws. The largest absolute difference in mean loss was 8.42e-07.

At 4,024 searched roots, search visited a game-ending pass. The recorded signed return agreed with the referee in every case. The player chose a known losing pass despite a legal placement on 351 turns. Of these, 340 were sampled from visit counts and 11 came from the maximum-visit rule. Across both rules, 210 of those passes had or tied for the most visits. [Counts and source hashes](../../results/checks/independent-go.json)
<!-- end counts -->

**Why can search choose a known loss?** Visits already spent exploring a move still count after its value becomes known. Sampling can pick that move, and even a most-visited move can lose. The [referee and search review](independent-go-search.md) checks terminal signs, alternatives, self-capture, position repetition and scoring. Passing earns no bonus. A legal placement keeps the game going and could still lose. We found no evidence in these checks of fabricated wins, extra reward for passing, or an interrupted game scored as a draw. They cannot exclude every way to exploit an opponent or a learning objective.

**Could the code fit an easier objective?** Yes. Cross-entropy rewards predicting the search distribution, including bad moves. A value predictor can reduce mean squared error by predicting frequent outcomes. Neither objective alone establishes improvement against another player. Positions, search targets and outcomes change together during training. The [architecture and loss review](independent-architecture.md) checks what gradients optimize and how the first block differs from the proposed curriculum. The [limited CPU comparison](independent-readout.md) tests predicted scores with the saved text fixed. It does not show that the explanation is true, causes good play, or would regenerate identically.

**Could selection explain the findings?** The [amendment history](../amendments.md) records changes after development outcomes. Retaining failed attempts and declaring a new screen before the corresponding matches limits selective reporting. It does not turn the sequence of development screens into one confirmatory test. Treat the examples, opening sensitivity, and this review as descriptive. Keep the original [register](../../protocol/jobs.csv) and [preregistration](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/preregistration-v1/reports/preregistration.md) fixed. Do not select a winning arm and pool it with its predecessors.

**Could there be leakage?** The [opening comparison](independent-statistics.md) found no matching evaluation opening endpoint in the corresponding pilot self-play histories, allowing rotations, reflections and transpositions. This leaves shared short prefixes, later common positions, unknown pretraining exposure and development-driven design choices. Shared initialization, identical prompts and reuse of the first block in the proposed conditional run induce dependencies. Distinguish sharing built into a paired design from a new replication.

**How much uncertainty remains?** A paired opening interval describes variation across those openings conditional on the trained player. A constant bootstrap interval after all losses does not prove a zero population win probability. Games nested in a single training run cannot resolve sensitivity to initialization or hyperparameters. No completed matched ablation isolates pretraining, search, LoRA, teacher data or the generated reason. The [planned comparisons](../comparisons.md) remain useful controls. Keep the uncertainty at the level being sampled, as in the [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist) and [few-run reinforcement learning guidance](https://proceedings.neurips.cc/paper_files/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf).

## Corrections and remaining work

- The README now distinguishes draws in direct play from the searched comparison. The dashboard defines ties in its training agreement statistic. The conditional pass table reports opportunities even when none occurred. The manuscript restores the missing mathematical symbols in its pass-target equation, corrects references and adds the independent checks.
- [Rebuild the evidence](../../docs/audit.md#independent-scientific-review) before interpreting the corrected surfaces. Original measurements and dated protocols remain intact. The [archived records](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay) support the numerical checks. The unfinished language journal and exact local adapters are required for the corresponding deeper checks.
- Keep all training postponed. A future resumption requires renewed direction, validation of the saved worker state and a compatible revision. Follow the [language decision rule](../language-protocol.md#question-and-decision) and [run schedule](../runs.md). A new training scheme that changes which passes can be selected would need its own prospective comparison.

## Coverage

Run `uv run --no-sync python tests/test_independent_publication.py` from the audit revision with full Git history. The [preservation check](../../tests/test_independent_publication.py) compares README headings, image references, links and generated section markers with the pre-audit tree. It compares embedded PDF images and links, verifies that the site and repository serve identical study data, and rejects changes to existing measurements. The only new top-level field is the dated review. The dashboard screenshots were rebuilt with software rendering.

The review used primary methods, code and saved results independently of earlier review conclusions. Coverage includes the registration and amendments, game histories and updates listed above, generated publication sources, paper, README, experiment records, site and Hub cards. Earlier audits were excluded as evidence. Historical records remain available. Link and format checks do not certify every external claim. No accelerator execution, full retraining, new match campaign, complete generation replay or causal intervention on explanations was performed.
