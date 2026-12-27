# Observations from dev-pilot-post-A-02

Only paired matches can establish a change in measured playing strength. Paired matches are pending. [Outcome predictions, ending decisions and examples](values.md). First and last minibatch losses were 4.1294 and 1.0182. These batches differ. They cannot isolate the effect of learning.

In the last block of dev-pilot-post-A-02, 1,065/1,440 opening decisions with alternatives put all 16 visits on the first move explored. The second traversal repeated that move 1,439/1,440 times with the recorded value term and 1,435/1,440 times with that term set to zero. Removing it prevented 4 repeats and introduced 0. This exploratory replay measures search behavior. It cannot establish a change in playing strength. [Opening analysis and all blocks](search.md).

[Record and measurements](../../../results/runs/dev-pilot-post-A-02.json) · [Experiment](experiment.md) · [Methods](../../standardized-methods-review.md)
