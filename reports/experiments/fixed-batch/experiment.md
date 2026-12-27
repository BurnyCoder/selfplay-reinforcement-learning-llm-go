# Can the initial player memorize a balanced sample?

The initial post-trained player met the fixed-batch criteria after 128 updates on 4 positions. The largest policy KL was 5.801e-05 nats and the largest absolute outcome error was 0.0003008. These positions were used for training. The test measures memorization.

[Prospective criteria](../../reviews/07-fixed-batch.md) · [Raw predictions](../../../results/checks/fixed-batch.json) · [Source](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/tree/510540b47247e4f0fcc4b7a1bd3efa06952ceeb2) · [Pilot](../dev-pilot-post-A-02/experiment.md) · [Lessons](learnings.md)

![Maximum errors across the fixed positions](../../../docs/assets/fit.png)

We restored the pilot's initial adapters and heads on the same frozen Qwen decoder. A fresh optimizer repeatedly fitted the same first-block search targets and terminal outcomes. Each player color has both signs of reward. This rules out predicting the outcome perfectly from color alone. The examples entered no study initialization. [Procedure](../../../src/go_study/fit_run.py).

| Prediction | Policy CE | Mean KL | Worst KL | Outcome MSE | Worst absolute error |
|---|---:|---:|---:|---:|
| Uniform moves, value zero | 3.42351 | 3.36507 | 4.30407 | 1 | 1 |
| Initial player | 3.29904 | 3.2406 | 4.09825 | 1.03078 | 1.12424 |
| Final fit | 0.058466 | 1.80359e-05 | 5.80105e-05 | 2.31893e-08 | 0.000300765 |

The move distribution is normalized over legal actions only. Cross-entropy (CE) includes the uncertainty of the target distribution. KL is the excess over target entropy, in natural-log units. Mean squared error (MSE) measures the value error against the signed game result. A uniform baseline assigns the same probability to every legal move and predicts zero value. Its top move is undefined up to ties. [Equations](../../reviews/07-fixed-batch.md).

Both head gradients must be finite and positive in norm. The initial policy and value gradient norms were 59.1421 and 30.3405. Every final KL must be at most 0.10 and every absolute outcome error at most 0.25. The largest absolute loss reconstruction error was 1.68e-07. Elapsed time in the final process was 114.7 seconds including model loading, optimization and a fresh reload.

Sampled peaks for dev-fit-post-A-02 on the local GPU process interval include GPU % 21, VRAM MiB 4087.1, CPU % 47.0, system RAM GiB 21.022, process GiB 2.531, GPU W 34.396. Estimated whole-GPU energy 0.8164 Wh. Electricity cost unknown without a tariff. These readings include other GPU use and exclude CPU energy. No cloud job was billed.

### dev-pilot-post-A-02/b01/g0000019/81

```text
Go 9x9 komi 7 turn W last J3 passes 0
X . X X . . . X .
O O O O X X . X X
. . . X X X . . X
. X O O X . X X X
X X X O X X . X X
. X X . . X X X X
X X X O O O O X X
X X . O O O O X X
. O O O O O O O O
Move
```

Search target C7 0.0625, pass 0.9375. Signed outcome -1. Initial choice E9 with value -0.11750. Final choice pass with value -0.99999. Final KL 5.8011e-05 nats. Absolute outcome error 9.4175e-06.

### dev-pilot-post-A-02/b01/g0000024/59

```text
Go 9x9 komi 7 turn W last J7 passes 0
X . . O O . O O X
. X . X . O O O X
X . O X O X . X X
O X X O . X X O .
O O X . X O O O X
X . O O . O . X X
X X X O O O O . .
O . O . X . X . O
X . X . X X . X O
Move
```

Search target B9 1. Signed outcome +1. Initial choice J3 with value -0.12399. Final choice B9 with value +0.99999. Final KL 5.6752e-06 nats. Absolute outcome error 5.5432e-06.

### dev-pilot-post-A-02/b01/g0000019/52

```text
Go 9x9 komi 7 turn B last F8 passes 0
X . X X O O O X .
O O O O . O O X X
. . . X . X O . .
. . O . X . X . X
X . . O . X . X .
. X X . . X . X .
X X X . . O O X .
. . . . O . O X X
. O O X O O O . O
Move
```

Search target E7 1. Signed outcome +1. Initial choice J3 with value -0.12424. Final choice E7 with value +0.99970. Final KL 4.2863e-06 nats. Absolute outcome error 0.00030077.

### dev-pilot-post-A-02/b01/g0000004/8

```text
Go 9x9 komi 7 turn B last H3 passes 0
O . . . . . . . .
. . . . . . . . .
. . . . . . . . .
X . . O . . . . .
. . . . . . . . .
. . . . . . . . .
. . . . . . . O .
. . X . . O X . .
X . . . . . . . .
Move
```

Search target F8 1. Signed outcome -1. Initial choice J1 with value -0.09609. Final choice F8 with value -0.99995. Final KL 4.1718e-06 nats. Absolute outcome error 4.667e-05.
