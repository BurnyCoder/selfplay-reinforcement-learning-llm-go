# Can the search safely reuse the first score for a board?

**Exploratory engineering review · 27 December 2026.** The [first public prefix](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/tree/0c0ec8a758e17cced0e39384d3699c7ff4daff60/runs/dev-pilot-post-A-02) had already been released when this analysis began. We inspected prompt repetition and discrepancies in the unmasked scores before writing the check for legal moves. No study games or strength matches entered this calculation. [Protocol](../preregistration.md) · [Plan for the study lock](06-study-lock.md)

## Why this matters

[Go engines can reuse predictions](https://github.com/lightvector/KataGo/blob/v1.19.0/cpp/neuralnet/nneval.cpp#L1200-L1211). A full search often reaches a board that another search already evaluated. Avoiding a network call would save time. A shortcut that changes the network outputs could change how the tree grows. [PyTorch's numerical accuracy notes](https://docs.pytorch.org/docs/2.16/notes/numerical_accuracy.html#batched-computations-or-slice-computations) describe how different ways of grouping floating-point operations can affect a result. We asked what actually happened here.

<!-- begin batches -->
Awaiting replay.
<!-- end batches -->

## How to interpret the comparison

The [replay](../../src/go_study/actor_batches.py) reconstructs each original game with its assigned random streams and the [production search](../../src/go_study/search.py). It checks every input prompt in order, feeds back the saved scores, and requires exact equality of the reconstructed game records, including priors, visits, target distributions, moves and results. An input may be a root or a deeper node. The same search can request many inputs. Observations in the table are dependent. They provide no sample of independent training seeds.

For each exact prompt string, including turn and last move, compare subsequent responses with the **first** appearance under that frozen actor. Clear the reference after every block. The same-size comparison starts a new reference for each prompt and number of boards in the call. A repeated prompt in the same call counts. Equality means equality of every logged numeric score and the value. The [encoder](../../src/go_study/encoding.py) pads each batch on the right. Neither batch size nor padding was randomized. This comparison alone cannot isolate the cause of the differences.

To check the best legal moves, apply the current node's [Tromp–Taylor mask](../../src/go_study/go.py) to both score vectors before comparing the sets of maxima. Different histories can have different forbidden moves under [positional superko](https://tromp.github.io/go.html). A tie can change the set without removing every shared choice. Disjoint sets imply different choices for a greedy player under any tie break. Actual self-play samples from search visits. This check does not replay alternative search paths, change a training target or estimate wins from the proposed shortcut.

A whole-call repeat requires the same ordered prompt list and identical outputs as its first occurrence within the block. The timing gaps use adjacent prediction events only, grouped by the **later** call's batch size. They include other work between log records, such as selecting leaves, tokenization and logging. They are wall-clock observations in a live process. They do not measure an isolated GPU operation or the time that caching would save.

**Decision.** Keep ordinary inference, the registered game order and the full history for every legal mask. A reload check should preserve batch composition. Reordering an entire batch internally is a different question from moving a position to a smaller batch. A future throughput change needs its own development test and a prospective record before use. The [runtime review](03-execution.md) describes the separate CUDA graph check.

## Reproduce without a GPU

Download the pilot folder specified in the table above, including the compressed actor trace, configuration, completed game blocks and timing files. Set `$pilot` to that local run directory and use the [project environment](../../docs/reproduce.md).

```powershell
uv run --no-sync go-study pilot-batches --folder $pilot
```

The supplied-folder mode reads the public files and compares the full result with the [compact record](../../results/checks/pilot-batches.json). Only the original producer needs the private journals. `uv run --no-sync go-study report` regenerates the tables from the compact record. [Tests](../../tests/test_actor_batches.py) include overlapping ties, an illegal highest score, truncated inputs and altered visits.
