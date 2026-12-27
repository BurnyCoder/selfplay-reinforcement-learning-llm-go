# dev-timing9-post-A-01

[Timing record](../../../results/runs/dev-timing9-post-A-01.json) · [Settings](../../../protocol/study.toml) · [Learning notes](learnings.md)

Start Qwen/Qwen3.5-0.8B, arm A, seed 91000001, 9×9 Go. First block source pure. Training search puct. See [the registered comparison](../../preregistration.md) for hyperparameters and rationale. Total training time in recorded blocks was 43.74 minutes.

The player has 1,436,755 trainable entries out of 753,829,779 parameters, including its adapters and output layers where present. [Code at training start](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/tree/a996c8e76c6472cafb9874d0db4a645fb6cb119f). CUDA graph replay was disabled.

Sampled peaks for dev-timing9-post-A-01 on the local GPU process interval include GPU % 100, VRAM MiB 4653.2, CPU % 100.0, system RAM GiB 22.465, process GiB 2.557, GPU W 60.522. Estimated whole-GPU energy 33.7434 Wh. Electricity cost unknown without a tariff. These readings include other GPU use and exclude CPU energy. No cloud job was billed.

This is a board-selection timing exercise, with no playing-strength test. First and last minibatch losses were 4.3002 and 3.3414. These batches differ. They cannot isolate the effect of learning.

In the last block of dev-timing9-post-A-01, 160/160 opening decisions with alternatives put all 16 visits on the first move explored. The second traversal repeated that move 160/160 times with the recorded value term and 19/160 times with that term set to zero. Removing it prevented 141 repeats and introduced 0. This exploratory replay measures search behavior. It cannot establish a change in playing strength. [Opening analysis and all blocks](search.md).

## Verifying the reinforcement learning update

We reconstructed the policy, value and total losses for all 82 steps from 5,248 signed game positions. Largest absolute error 8e-07. [Recompute from the public outputs](../../../docs/audit.md) · [Training data](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/tree/main/runs/dev-timing9-post-A-01)

| Start to checkpoint | Component | Changed | Total | L2 distance |
|---|---|---:|---:|---:|
| first | Policy entries | 84,050 | 84,050 | 0.272106 |
| first | Text entries | 1,351,560 | 1,351,680 | 1.74012 |
| first | Value entries | 1,025 | 1,025 | 0.0370833 |
| first | Effective LoRA matrices | 30 | 30 | 1.77004 |
| final | Policy entries | 84,050 | 84,050 | 0.554822 |
| final | Text entries | 1,351,568 | 1,351,680 | 2.22996 |
| final | Value entries | 1,025 | 1,025 | 0.0284267 |
| final | Effective LoRA matrices | 30 | 30 | 2.3707 |

The table counts changed scalar entries and, separately, changed LoRA products. The L2 distance measures the magnitude of the change in each group. It has no direct interpretation in units of Go strength.

![Loss and reward curves for dev-timing9-post-A-01](../../../docs/assets/training-dev-timing9-post-A-01.png)

## Training blocks

| Block | Games | Positions | Selected | Unused | Qwen evaluations | Seconds | Selected/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 2,119 | 2,112 | 7 | 32,851 | 960.030 | 2.1999 |
| 2 | 16 | 1,588 | 1,536 | 52 | 25,926 | 890.938 | 1.7240 |
| 3 | 16 | 1,614 | 1,600 | 14 | 23,885 | 773.187 | 2.0694 |

Positions include all completed game moves. Selected positions enter optimization once. Evaluation counts sum individual root and leaf predictions in the stored searches. A batched forward can evaluate several positions. Relabeled games retain the parent search work. They add separate teacher calls.

| Block | Black wins / draws / White wins | Passes | Two-move games | Mean root support |
|---:|---:|---:|---:|---:|
| 1 | 9 / 0 / 7 | 148 | 0 | 2.514 |
| 2 | 8 / 2 / 6 | 172 | 0 | 2.351 |
| 3 | 5 / 5 / 6 | 180 | 0 | 1.133 |

Root support counts distinct actions visited in a search, averaged across decisions. A two-move game ends with two immediate passes. These observations describe how the data were generated. Self-play results cannot measure improvement over a fixed opponent.

## Fitting the policy and value

| Block | Updates | Total loss | Policy | Value MSE | KL | Network entropy | Target entropy | Top agreement |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 33 | 4.319 | 3.283 | 1.036 | 2.827 | 2.828 | 0.456 | 9.3% |
| 2 | 24 | 3.899 | 3.031 | 0.867 | 2.702 | 2.938 | 0.329 | 21.8% |
| 3 | 25 | 3.537 | 2.729 | 0.808 | 2.675 | 2.734 | 0.054 | 29.0% |

Each cell averages the recorded minibatch means within a block. The [total loss](../../../src/go_study/learning.py) adds policy cross-entropy to the mean squared error (MSE) of the signed outcome estimate. [Entropy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html) measures how spread out the legal move probabilities are, in nats. KL measures divergence from the target to the network. It equals policy cross-entropy minus target entropy before rounding. Top agreement compares the most likely legal moves, taking the [first maximum](https://docs.pytorch.org/docs/2.16/generated/torch.argmax.html) on ties. Agreement is a training measure, distinct from win rate. Both the positions and the targets can change between blocks.
