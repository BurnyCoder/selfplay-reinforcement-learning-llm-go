# dev-control-base-A-03

[Development record](../../../results/runs/dev-control-base-A-03.json) · [Settings](../../../protocol/study.toml) · [Learning notes](learnings.md)

Start Qwen/Qwen3.5-0.8B-Base, arm A, seed 91000003, 9×9 Go. First block source pure. Training search puct. See [the registered comparison](../../preregistration.md) for hyperparameters and rationale. Total training time in recorded blocks was 62.09 minutes.

The player has 1,436,755 trainable entries out of 753,829,779 parameters, including its adapters and output layers where present. [Code at training start](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/tree/6ac2ca7bc9b7978666086cff02361d9fb2c93df3). CUDA graph replay was disabled.

Sampled peaks for dev-control-base-A-03 on the local GPU process interval include GPU % 97, VRAM MiB 4085.1, CPU % 70.4, system RAM GiB 21.195, process GiB 2.591, GPU W 60.737. Estimated whole-GPU energy 43.8453 Wh. Electricity cost unknown without a tariff. These readings include other GPU use and exclude CPU energy. No cloud job was billed.

Only paired matches can establish a change in measured playing strength. Fixed-opponent matches are pending. First and last minibatch losses were 3.8692 and 3.6430. These batches differ. They cannot isolate the effect of learning.

In the last block of dev-control-base-A-03, 0/320 opening decisions with alternatives put all 16 visits on the first move explored. This exploratory replay measures search behavior. It cannot establish a change in playing strength. [Opening analysis and all blocks](search.md).

## Verifying the reinforcement learning update

We reconstructed the policy, value and total losses for all 48 steps from 3,072 signed game positions. Largest absolute error 7.14e-07. [Recompute from the public outputs](../../../docs/audit.md) · [Training data](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/tree/main/runs/dev-control-base-A-03)

| Start to checkpoint | Component | Changed | Total | L2 distance |
|---|---|---:|---:|---:|
| first | Policy entries | 84,050 | 84,050 | 0.340938 |
| first | Text entries | 1,351,568 | 1,351,680 | 2.1246 |
| first | Value entries | 1,025 | 1,025 | 0.0668394 |
| first | Effective LoRA matrices | 30 | 30 | 2.19338 |
| final | Policy entries | 84,050 | 84,050 | 0.340938 |
| final | Text entries | 1,351,568 | 1,351,680 | 2.1246 |
| final | Value entries | 1,025 | 1,025 | 0.0668394 |
| final | Effective LoRA matrices | 30 | 30 | 2.19338 |

The table counts changed scalar entries and, separately, changed LoRA products. The L2 distance measures the magnitude of the change in each group. It has no direct interpretation in units of Go strength.

![Loss and reward curves for dev-control-base-A-03](../../../docs/assets/training-dev-control-base-A-03.png)

## Training blocks

| Block | Games | Positions | Selected | Unused | Qwen evaluations | Seconds | Selected/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 6,498 | 3,072 | 3,426 | 109,525 | 3725.234 | 0.8246 |

Positions include all completed game moves. Selected positions enter optimization once. Evaluation counts sum individual root and leaf predictions in the stored searches. A batched forward can evaluate several positions. Relabeled games retain the parent search work. They add separate teacher calls.

| Block | Black wins / draws / White wins | Passes | Two-move games | Mean root support |
|---:|---:|---:|---:|---:|
| 1 | 9 / 1 / 22 | 154 | 0 | 2.382 |

Root support counts distinct actions visited in a search, averaged across decisions. A two-move game ends with two immediate passes. These observations describe how the data were generated. Self-play results cannot measure improvement over a fixed opponent.

## Fitting the policy and value

| Block | Updates | Total loss | Policy | Value MSE | KL | Network entropy | Target entropy | Top agreement |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 48 | 3.913 | 3.071 | 0.842 | 2.745 | 2.679 | 0.326 | 12.9% |

Each cell averages the recorded minibatch means within a block. The [total loss](../../../src/go_study/learning.py) adds policy cross-entropy to the mean squared error (MSE) of the signed outcome estimate. [Entropy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html) measures how spread out the legal move probabilities are, in nats. KL measures divergence from the target to the network. It equals policy cross-entropy minus target entropy before rounding. Top agreement compares the most likely legal moves, taking the [first maximum](https://docs.pytorch.org/docs/2.16/generated/torch.argmax.html) on ties. Agreement is a training measure, distinct from win rate. Both the positions and the targets can change between blocks.
