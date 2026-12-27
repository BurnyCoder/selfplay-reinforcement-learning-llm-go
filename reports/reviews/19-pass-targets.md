# What the pilot taught its policy about passing

**27 December 2026 · post hoc.** The trained pilot lost the [searched matches](../experiments/head-to-head/experiment.md) and often passed as White. Before comparing Base we asked whether its predecessor's *actual training sample* contained the same behavior. The [complete table](../experiments/dev-pilot-post-A-02/training-passes.md) reports all blocks, with and without restricting the analysis to turns from wins. The question and the winning-game subset arose after looking at the data. There is no confirmatory test.

## Reconstruction

I counted passes in an independent pass through the [public games and selection lists](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/tree/7d8d2adffc635111df073ae2df51c3b9c5864522/runs/dev-pilot-post-A-02/blocks). I read the last entry of each normalized target, indexed by game and move number, and separated colors by parity. The [replay](../../src/go_study/root_visits.py) verifies the two digests per block, reconstructs the selection, checks legal choices and visits and compares the recorded target with normalized counts. The [published calculation](../../src/go_study/training_passes.py) sums integer visits. The local and downloaded archives gave identical results. [Test cases](../../tests/test_training_passes.py) distinguish an unselected pass, a forced pass, a draw, a partially supported pass and a win in the opposite color.

## Interpretation and limits

The [policy loss](../../src/go_study/learning.py) fits the search target even if the player ultimately loses. The [value loss](../../src/go_study/learning.py) fits the result for that player. Excluding losses from this descriptive table cannot simulate a different training trajectory. Many policy targets still favor passing in White wins. Some passes may have been optimal, particularly [when an immediate pass wins](10-development-values.md). Later games may be shorter, so shifts in the types of positions sampled can change pass rates without a comparable change at identical inputs. The opening columns help check this explanation without controlling for all board differences.

The [literature update](../literature-review.md#after-the-pilot-loss--learning-to-pass-and-evaluating-leaves) motivates separate tests of exploration and value errors. Passing frequency remains a mechanism to investigate. The [checkpoint match](17-recovery-matches.md) is the measure of improvement. No pass filtering, search budget increase or opponent change enters that comparison.
