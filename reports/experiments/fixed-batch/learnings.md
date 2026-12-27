# Fixed-batch observations

The initial post-trained player met the fixed-batch criteria after 128 updates on 4 positions. The largest policy KL was 5.801e-05 nats and the largest absolute outcome error was 0.0003008. These positions were used for training. The test measures memorization.

The check shows that the optimizer can fit these labels. A weak match score could still reflect limited exploration, poor targets or a failure to generalize.

[Every prediction and criterion](experiment.md) · [Prior rationale](../../reviews/07-fixed-batch.md)
