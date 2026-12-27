# dev-pilot-post-A-02

[Development record](../../../results/runs/dev-pilot-post-A-02.json) · [Settings](../../../protocol/study.toml) · [Learning notes](learnings.md)

Start Qwen/Qwen3.5-0.8B, arm A, seed 91000002, 9×9 Go. First block source pure. Training search puct. See [the registered comparison](../../preregistration.md) for hyperparameters and rationale. Total training time in recorded blocks was 334.42 minutes.

The player has 1,436,755 trainable entries out of 753,829,779 parameters, including its adapters and output layers where present. [Code at training start](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/tree/3d5a5d7d7af2a00071c429d1ab2d6ab2dca96005). CUDA graph replay was disabled.

These readings cover the last training process only. Earlier intervals and work lost to a checkpoint failure are separate. Sampled peaks for dev-pilot-post-A-02 on the local GPU process interval include GPU % 97, VRAM MiB 4186.0, CPU % 79.1, system RAM GiB 21.058, process GiB 2.565, GPU W 61.339. Estimated whole-GPU energy 227.9794 Wh. Electricity cost unknown without a tariff. These readings include other GPU use and exclude CPU energy. No cloud job was billed.

Only paired matches can establish a change in measured playing strength. Searched play 0.00% → 0.00% (+0.00 pp). Direct play 0.00% → 0.00% (+0.00 pp). [Outcome predictions, ending decisions and examples](values.md). First and last minibatch losses were 4.1294 and 1.0182. These batches differ. They cannot isolate the effect of learning.

In the last block of dev-pilot-post-A-02, 1,065/1,440 opening decisions with alternatives put all 16 visits on the first move explored. The second traversal repeated that move 1,439/1,440 times with the recorded value term and 1,435/1,440 times with that term set to zero. Removing it prevented 4 repeats and introduced 0. This exploratory replay measures search behavior. It cannot establish a change in playing strength. [Opening analysis and all blocks](search.md).

## Verifying the reinforcement learning update

We reconstructed the policy, value and total losses for all 768 steps from 49,152 signed game positions. Largest absolute error 8.42e-07. [Recompute from the public outputs](../../../docs/audit.md) · [Training data](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/tree/main/runs/dev-pilot-post-A-02)

| Start to checkpoint | Component | Changed | Total | L2 distance |
|---|---|---:|---:|---:|
| first | Policy entries | 84,050 | 84,050 | 0.320357 |
| first | Text entries | 1,351,568 | 1,351,680 | 2.14855 |
| first | Value entries | 1,025 | 1,025 | 0.017413 |
| first | Effective LoRA matrices | 30 | 30 | 2.1892 |
| final | Policy entries | 84,050 | 84,050 | 1.7072 |
| final | Text entries | 1,351,568 | 1,351,680 | 4.85779 |
| final | Value entries | 1,025 | 1,025 | 0.111682 |
| final | Effective LoRA matrices | 30 | 30 | 5.80101 |

The table counts changed scalar entries and, separately, changed LoRA products. The L2 distance measures the magnitude of the change in each group. It has no direct interpretation in units of Go strength.

![Loss and reward curves for dev-pilot-post-A-02](../../../docs/assets/training-dev-pilot-post-A-02.png)

## Training blocks

| Block | Games | Positions | Selected | Unused | Qwen evaluations | Seconds | Selected/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 4,258 | 3,072 | 1,186 | 65,385 | 1690.718 | 1.8170 |
| 2 | 48 | 4,386 | 3,072 | 1,314 | 59,556 | 1981.125 | 1.5506 |
| 3 | 48 | 3,467 | 3,072 | 395 | 53,505 | 1469.407 | 2.0906 |
| 4 | 64 | 3,140 | 3,072 | 68 | 45,860 | 1282.171 | 2.3959 |
| 5 | 96 | 3,179 | 3,072 | 107 | 44,537 | 1262.922 | 2.4325 |
| 6 | 112 | 3,235 | 3,072 | 163 | 42,389 | 1209.016 | 2.5409 |
| 7 | 128 | 3,334 | 3,072 | 262 | 45,700 | 1212.953 | 2.5327 |
| 8 | 128 | 3,265 | 3,072 | 193 | 42,892 | 1146.359 | 2.6798 |
| 9 | 128 | 3,081 | 3,072 | 9 | 39,565 | 1132.375 | 2.7129 |
| 10 | 128 | 3,148 | 3,072 | 76 | 39,014 | 1065.047 | 2.8844 |
| 11 | 128 | 3,098 | 3,072 | 26 | 39,442 | 1072.969 | 2.8631 |
| 12 | 128 | 3,089 | 3,072 | 17 | 38,935 | 1056.109 | 2.9088 |
| 13 | 128 | 3,156 | 3,072 | 84 | 40,456 | 1088.000 | 2.8235 |
| 14 | 144 | 3,408 | 3,072 | 336 | 43,483 | 1127.688 | 2.7242 |
| 15 | 144 | 3,406 | 3,072 | 334 | 42,871 | 1159.250 | 2.6500 |
| 16 | 144 | 3,405 | 3,072 | 333 | 41,367 | 1109.094 | 2.7698 |

Positions include all completed game moves. Selected positions enter optimization once. Evaluation counts sum individual root and leaf predictions in the stored searches. A batched forward can evaluate several positions. Relabeled games retain the parent search work. They add separate teacher calls.

| Block | Black wins / draws / White wins | Passes | Two-move games | Mean root support |
|---:|---:|---:|---:|---:|
| 1 | 14 / 1 / 17 | 303 | 0 | 1.224 |
| 2 | 6 / 19 / 23 | 542 | 0 | 1.585 |
| 3 | 10 / 16 / 22 | 474 | 0 | 2.045 |
| 4 | 13 / 28 / 23 | 633 | 0 | 2.100 |
| 5 | 16 / 48 / 32 | 788 | 0 | 1.872 |
| 6 | 10 / 68 / 34 | 826 | 0 | 1.711 |
| 7 | 67 / 58 / 3 | 1,171 | 0 | 1.591 |
| 8 | 65 / 42 / 21 | 1,071 | 0 | 1.759 |
| 9 | 51 / 41 / 36 | 1,028 | 0 | 1.546 |
| 10 | 63 / 44 / 21 | 1,070 | 0 | 1.455 |
| 11 | 50 / 52 / 26 | 1,039 | 0 | 1.656 |
| 12 | 45 / 70 / 13 | 1,061 | 0 | 1.630 |
| 13 | 46 / 70 / 12 | 1,060 | 0 | 1.574 |
| 14 | 34 / 76 / 34 | 1,147 | 0 | 1.395 |
| 15 | 37 / 54 / 53 | 1,129 | 0 | 1.447 |
| 16 | 39 / 78 / 27 | 1,162 | 0 | 1.316 |

Root support counts distinct actions visited in a search, averaged across decisions. A two-move game ends with two immediate passes. These observations describe how the data were generated. Self-play results cannot measure improvement over a fixed opponent.

## Fitting the policy and value

| Block | Updates | Total loss | Policy | Value MSE | KL | Network entropy | Target entropy | Top agreement |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 48 | 4.445 | 3.398 | 1.047 | 3.284 | 2.972 | 0.114 | 6.2% |
| 2 | 48 | 3.959 | 3.354 | 0.605 | 3.081 | 3.255 | 0.273 | 12.4% |
| 3 | 48 | 4.052 | 3.401 | 0.650 | 3.119 | 3.351 | 0.282 | 15.7% |
| 4 | 48 | 3.861 | 3.320 | 0.541 | 3.001 | 3.287 | 0.319 | 23.4% |
| 5 | 48 | 3.278 | 2.838 | 0.440 | 2.504 | 2.822 | 0.334 | 35.1% |
| 6 | 48 | 2.499 | 2.152 | 0.348 | 1.817 | 2.205 | 0.335 | 47.9% |
| 7 | 48 | 1.646 | 1.262 | 0.383 | 1.021 | 1.368 | 0.241 | 74.0% |
| 8 | 48 | 1.583 | 1.055 | 0.528 | 0.740 | 1.079 | 0.315 | 82.4% |
| 9 | 48 | 1.449 | 0.826 | 0.623 | 0.555 | 0.857 | 0.271 | 88.9% |
| 10 | 48 | 1.172 | 0.707 | 0.465 | 0.486 | 0.735 | 0.221 | 91.2% |
| 11 | 48 | 1.202 | 0.737 | 0.465 | 0.474 | 0.738 | 0.263 | 91.2% |
| 12 | 48 | 1.108 | 0.746 | 0.362 | 0.492 | 0.744 | 0.254 | 91.6% |
| 13 | 48 | 1.164 | 0.833 | 0.331 | 0.568 | 0.833 | 0.265 | 86.9% |
| 14 | 48 | 1.035 | 0.637 | 0.398 | 0.446 | 0.672 | 0.191 | 91.9% |
| 15 | 48 | 1.115 | 0.638 | 0.477 | 0.446 | 0.605 | 0.192 | 95.5% |
| 16 | 48 | 0.899 | 0.555 | 0.343 | 0.400 | 0.581 | 0.155 | 94.7% |

Each cell averages the recorded minibatch means within a block. The [total loss](../../../src/go_study/learning.py) adds policy cross-entropy to the mean squared error (MSE) of the signed outcome estimate. [Entropy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html) measures how spread out the legal move probabilities are, in nats. KL measures divergence from the target to the network. It equals policy cross-entropy minus target entropy before rounding. Top agreement compares the most likely legal moves, taking the [first maximum](https://docs.pytorch.org/docs/2.16/generated/torch.argmax.html) on ties. Agreement is a training measure, distinct from win rate. Both the positions and the targets can change between blocks.

## Matched evaluation

We recorded 192 of 192 scheduled games in 56.99 minutes of match batches. Each color score is a percentage of available match points. A draw earns half a point.

| Mode | Weights | Opponent | Win / draw / loss | Black | White | Combined |
|---|---|---|---:|---:|---:|---:|
| Search | start | tactical | 0 / 0 / 8 | 0.00% | 0.00% | 0.00% |
| Search | start | uct | 0 / 0 / 8 | 0.00% | 0.00% | 0.00% |
| Search | start | uniform | 1 / 0 / 7 | 0.00% | 25.00% | 12.50% |
| Search | start | eye | 0 / 0 / 8 | 0.00% | 0.00% | 0.00% |
| Search | start | kata8 | 0 / 0 / 8 | 0.00% | 0.00% | 0.00% |
| Search | start | kata64 | 0 / 0 / 8 | 0.00% | 0.00% | 0.00% |
| Search | final | tactical | 0 / 0 / 8 | 0.00% | 0.00% | 0.00% |
| Search | final | uct | 0 / 0 / 8 | 0.00% | 0.00% | 0.00% |
| Search | final | uniform | 0 / 0 / 8 | 0.00% | 0.00% | 0.00% |
| Search | final | eye | 0 / 0 / 8 | 0.00% | 0.00% | 0.00% |
| Search | final | kata8 | 0 / 0 / 8 | 0.00% | 0.00% | 0.00% |
| Search | final | kata64 | 0 / 0 / 8 | 0.00% | 0.00% | 0.00% |
| Direct | start | tactical | 0 / 0 / 8 | 0.00% | 0.00% | 0.00% |
| Direct | start | uct | 0 / 0 / 8 | 0.00% | 0.00% | 0.00% |
| Direct | start | uniform | 0 / 0 / 8 | 0.00% | 0.00% | 0.00% |
| Direct | start | eye | 0 / 0 / 8 | 0.00% | 0.00% | 0.00% |
| Direct | start | kata8 | 0 / 0 / 8 | 0.00% | 0.00% | 0.00% |
| Direct | start | kata64 | 0 / 0 / 8 | 0.00% | 0.00% | 0.00% |
| Direct | final | tactical | 0 / 0 / 8 | 0.00% | 0.00% | 0.00% |
| Direct | final | uct | 0 / 0 / 8 | 0.00% | 0.00% | 0.00% |
| Direct | final | uniform | 1 / 0 / 7 | 0.00% | 25.00% | 12.50% |
| Direct | final | eye | 0 / 0 / 8 | 0.00% | 0.00% | 0.00% |
| Direct | final | kata8 | 0 / 0 / 8 | 0.00% | 0.00% | 0.00% |
| Direct | final | kata64 | 0 / 0 / 8 | 0.00% | 0.00% | 0.00% |

| Mode | Panel | Start | Final | Gain (pp) | >0 | ≥5 | ≥10 | Restricted gain (pp) |
|---|---|---:|---:|---:|---|---|---|---:|
| Search | Tactical + UCT | 0.00% | 0.00% | +0.00 | No | No | No | +0.00 |
| Search | Four bots | 3.12% | 0.00% | -3.12 | No | No | No | -3.12 |
| Search | Four + KataGo | 2.50% | 0.00% | -2.50 | No | No | No | -2.50 |
| Direct | Tactical + UCT | 0.00% | 0.00% | +0.00 | No | No | No | +0.00 |
| Direct | Four bots | 0.00% | 3.12% | +3.12 | Yes | No | No | +3.12 |
| Direct | Four + KataGo | 0.00% | 2.50% | +2.50 | Yes | No | No | +2.50 |

The primary calculation retains every opening. The restricted estimate excludes 0 opening families also seen during training. 4 openings remain. The five-opponent panel averages the two KataGo settings first. Only the original direct-play primary statistic of registered Base A seeds determines the study verdict. See the [protocol](../../preregistration.md#decision-and-uncertainty).

## The same opening before and after training

![Opponent scores and paired board decisions](../../../docs/assets/match-dev-pilot-post-A-02.png)

Each example is the first decision by Black against the tactical bot. The first opening in the [schedule](../../reviews/12-paired-examples.md) fixes the input. The visit count applies only to search. Prior is the network probability of the played move. Value is the estimated signed result. The actual Black margin includes komi. A result depends on the whole continuation, so this example has no unique best-move label.

```text
Go 9x9 komi 7 turn B last F8 passes 0
. . . . . . . . .
. . . . . O . . .
. . . . . . X . .
. . . . . . . . .
. . X . . . . . .
. . . . . . O . .
. . . . . . . . .
. . . . . . . . .
. . . . . . . . .
Move
```

| Mode | Weights | Played | Prior | Visits | Value | Black margin | Points |
|---|---|---|---:|---:|---:|---:|---:|
| Search | start | J1 | 1.743% | 16 | -0.0831 | -88 | 0 |
| Search | final | H4 | 93.276% | 14 | +0.0190 | -88 | 0 |
| Direct | start | J1 | 1.743% | — | -0.0831 | -88 | 0 |
| Direct | final | H4 | 93.276% | — | +0.0190 | -88 | 0 |

## How often did Qwen pass?

Each record below combines both colors and all six opponent settings by game. KataGo appears twice here. These counts describe the games and do not replace the opponent-weighted panels. Pass counts cover early Qwen turns with a legal placement, pooled across settings. Longer continuations can supply more eligible turns.

- Search, start weights · W/D/L 1/0/47 · early passes as Black 0/120 and White 0/120.
- Search, final weights · W/D/L 0/0/48 · early passes as Black 0/120 and White 39/120.
- Direct, start weights · W/D/L 0/0/48 · early passes as Black 0/120 and White 0/120.
- Direct, final weights · W/D/L 1/0/47 · early passes as Black 0/120 and White 67/119.

Each fraction counts passes over Qwen turns with a legal placement. B and W indicate Qwen's color. Early covers the first 10 individual moves by either side after the assigned opening. All includes that window. A dash means no eligible turns. Forced counts passes with no legal placement across both colors. Mean moves counts all turns by both players after the opening, including passes. Longer games can supply more decisions. [Definition and interpretation](../../reviews/15-early-passes.md).

| Opponent | Mode | Weights | Games | Mean moves | Early B | Early W | All B | All W | Forced |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Tactical | Search | start | 8 | 130.00 | 0/20 | 0/20 | 142/251 | 129/246 | 21 |
| UCT | Search | start | 8 | 69.75 | 0/20 | 0/20 | 27/100 | 44/177 | 0 |
| Uniform | Search | start | 8 | 113.75 | 0/20 | 0/20 | 87/257 | 51/193 | 4 |
| Eye | Search | start | 8 | 129.50 | 0/20 | 0/20 | 116/269 | 86/239 | 8 |
| KataGo 8 | Search | start | 8 | 98.88 | 0/20 | 0/20 | 31/207 | 31/186 | 1 |
| KataGo 64 | Search | start | 8 | 106.00 | 0/20 | 0/20 | 56/203 | 61/218 | 2 |
| Tactical | Search | final | 8 | 138.50 | 0/20 | 6/20 | 183/272 | 234/260 | 20 |
| UCT | Search | final | 8 | 65.50 | 0/20 | 6/20 | 26/81 | 164/179 | 0 |
| Uniform | Search | final | 8 | 67.88 | 0/20 | 7/20 | 43/98 | 158/172 | 0 |
| Eye | Search | final | 8 | 135.75 | 0/20 | 8/20 | 138/274 | 229/255 | 12 |
| KataGo 8 | Search | final | 8 | 73.50 | 0/20 | 6/20 | 74/178 | 97/114 | 0 |
| KataGo 64 | Search | final | 8 | 71.12 | 0/20 | 6/20 | 81/177 | 89/106 | 0 |
| Tactical | Direct | start | 8 | 129.50 | 0/20 | 0/20 | 143/250 | 132/245 | 21 |
| UCT | Direct | start | 8 | 78.50 | 0/20 | 0/20 | 55/186 | 51/126 | 0 |
| Uniform | Direct | start | 8 | 84.50 | 0/20 | 0/20 | 28/106 | 95/230 | 1 |
| Eye | Direct | start | 8 | 131.75 | 0/20 | 0/20 | 132/254 | 129/260 | 11 |
| KataGo 8 | Direct | start | 8 | 96.00 | 0/20 | 0/20 | 32/200 | 39/183 | 0 |
| KataGo 64 | Direct | start | 8 | 94.12 | 0/20 | 0/20 | 43/187 | 67/188 | 0 |
| Tactical | Direct | final | 8 | 135.50 | 0/20 | 12/20 | 194/272 | 239/251 | 17 |
| UCT | Direct | final | 8 | 60.25 | 0/20 | 12/20 | 27/123 | 105/116 | 0 |
| Uniform | Direct | final | 8 | 52.12 | 0/20 | 9/19 | 62/115 | 82/92 | 0 |
| Eye | Direct | final | 8 | 137.00 | 0/20 | 10/20 | 164/282 | 241/254 | 10 |
| KataGo 8 | Direct | final | 8 | 65.75 | 0/20 | 12/20 | 74/166 | 84/95 | 0 |
| KataGo 64 | Direct | final | 8 | 64.50 | 0/20 | 12/20 | 76/161 | 85/95 | 0 |

## Could a second pass secure an immediate win?

Taking the first winning second pass for Qwen would have changed 6 of 192 pilot matches and added 6 points across the scheduled games. This hypothetical total combines both checkpoints and modes. Official scores use the original moves.

Each game enters one category. None means no winning second pass for the learner. Taken and delayed are both observed wins. Draw and loss describe the actual outcomes after Qwen declined an immediate win. Replacing only the earliest opportunity ends the game without changing any preceding move. The [intervention](../../reviews/10-development-values.md) was specified after seeing self-play decisions and before the matches. [Changed games](../../../results/runs/dev-pilot-post-A-02.json) are under `paired.changes`.

| Mode | Weights | Opponent | None | Taken | Delayed | Draw | Loss | Extra points |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Search | start | tactical | 8 | 0 | 0 | 0 | 0 | 0 |
| Search | start | uct | 7 | 0 | 0 | 0 | 1 | 1 |
| Search | start | uniform | 5 | 1 | 0 | 0 | 2 | 2 |
| Search | start | eye | 8 | 0 | 0 | 0 | 0 | 0 |
| Search | start | kata8 | 8 | 0 | 0 | 0 | 0 | 0 |
| Search | start | kata64 | 8 | 0 | 0 | 0 | 0 | 0 |
| Search | final | tactical | 8 | 0 | 0 | 0 | 0 | 0 |
| Search | final | uct | 8 | 0 | 0 | 0 | 0 | 0 |
| Search | final | uniform | 8 | 0 | 0 | 0 | 0 | 0 |
| Search | final | eye | 8 | 0 | 0 | 0 | 0 | 0 |
| Search | final | kata8 | 8 | 0 | 0 | 0 | 0 | 0 |
| Search | final | kata64 | 8 | 0 | 0 | 0 | 0 | 0 |
| Direct | start | tactical | 8 | 0 | 0 | 0 | 0 | 0 |
| Direct | start | uct | 7 | 0 | 0 | 0 | 1 | 1 |
| Direct | start | uniform | 6 | 0 | 0 | 0 | 2 | 2 |
| Direct | start | eye | 8 | 0 | 0 | 0 | 0 | 0 |
| Direct | start | kata8 | 8 | 0 | 0 | 0 | 0 | 0 |
| Direct | start | kata64 | 8 | 0 | 0 | 0 | 0 | 0 |
| Direct | final | tactical | 8 | 0 | 0 | 0 | 0 | 0 |
| Direct | final | uct | 8 | 0 | 0 | 0 | 0 | 0 |
| Direct | final | uniform | 8 | 0 | 0 | 0 | 0 | 0 |
| Direct | final | eye | 8 | 0 | 0 | 0 | 0 | 0 |
| Direct | final | kata8 | 8 | 0 | 0 | 0 | 0 | 0 |
| Direct | final | kata64 | 8 | 0 | 0 | 0 | 0 | 0 |

Evaluation. Sampled peaks for dev-pilot-post-A-02 on the local GPU process interval include GPU % 48, VRAM MiB 2402.2, CPU % 68.2, system RAM GiB 21.767, process GiB 1.938, GPU W 54.812. Estimated whole-GPU energy 35.6257 Wh. Electricity cost unknown without a tariff. These readings include other GPU use and exclude CPU energy. No cloud job was billed.
