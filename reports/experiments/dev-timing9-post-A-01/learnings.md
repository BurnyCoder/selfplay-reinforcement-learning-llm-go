# Observations from dev-timing9-post-A-01

This is a board-selection timing exercise, with no playing-strength test. First and last minibatch losses were 4.3002 and 3.3414. These batches differ. They cannot isolate the effect of learning.

In the last block of dev-timing9-post-A-01, 160/160 opening decisions with alternatives put all 16 visits on the first move explored. The second traversal repeated that move 160/160 times with the recorded value term and 19/160 times with that term set to zero. Removing it prevented 141 repeats and introduced 0. This exploratory replay measures search behavior. It cannot establish a change in playing strength. [Opening analysis and all blocks](search.md).

[Record and measurements](../../../results/runs/dev-timing9-post-A-01.json) · [Experiment](experiment.md) · [Methods](../../standardized-methods-review.md)
