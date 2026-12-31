# CPU check of saved language predictions

## Scope fixed before checking the predictions

Do the saved probabilities correspond to the adapter and the recorded explanation? Recompute the [first opening](../../results/checks/language-opening.json) with the initial adapter and **all** [three published pass examples](../../results/checks/language-late-passes.json) with the first trained adapter. These examples were already selected for illustration. They cannot estimate how often a behavior occurs.

Check the [adapter digests](../../results/checks/dev-language-post-L-plain-02-first.json), replay each board, and keep the original prompt, explanation tokens and output cues. Report the maximum absolute difference in move logits, the highest scoring legal move (first index on ties), and total variation for both the legal policy and the win/draw/loss probabilities. Total variation is half the sum of absolute probability differences. It bounds the difference in probability of any event.

Flag differences exceeding 0.05 in either distribution or 0.10 in the signed value for investigation. The latter follows from the value range of −1 to +1. These are practical screens for a five percentage point shift in probability, chosen for this audit. They are neither statistical tests nor guarantees of numerical equivalence. Report all cases, including small changes that switch the top move. [PyTorch documents device and batch effects](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html).

## Results

**Unverified in the [subsequent evidence audit](evidence-audit.md).** The [archived comparison](../../results/checks/cpu-readout.json) preserves summary differences and choices. Without the full CPU vectors, we could check the flags but could not recompute the differences. The original measurements below remain available for reference and do not support the subsequent audit’s conclusions.

<!-- begin readout -->
| Adapter | Ply | Saved top | CPU top | Move TV | Outcome TV | Value error | Max logit error | Flag |
|---|---:|---|---|---:|---:|---:|---:|---|
| start | 1 | G3 | G3 | 0.01255 | 0.00035 | 0.00050 | 0.08945 | No |
| first | 31 | pass | pass | 0.00116 | 0.00338 | 0.00471 | 0.11754 | No |
| first | 32 | D1 | D1 | 0.01256 | 0.00999 | 0.01386 | 0.09534 | No |
| first | 35 | pass | pass | 0.00498 | 0.01158 | 0.00408 | 0.08737 | No |
<!-- end readout -->

TV denotes total variation. Both error columns report absolute differences. The [raw CPU measurements](../../results/checks/cpu-readout.json) show the same highest-scoring legal move in every case. None crossed the screening thresholds. The scores differed numerically, so a replay that regenerates the entire explanation or search could follow a different path. In particular, the most likely move before search can differ from the move actually played.

The [source and tolerances before inference](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/b55cfbb864eab647279ee47c9ebe8f233dd60d4a/reports/reviews/independent-readout.md) are also [mirrored on the Hub](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/blob/2b137fbdf564f443767a72dd1fa306d210508d9c/project/reports/reviews/independent-readout.md).

## Reproduction

Use the [locked environment and pinned post-trained decoder](../../docs/reproduce.md) and the original local exports under `GO_DATA/runs/dev-language-post-L-plain-02/exports/`. The unfinished run has no final release. In PowerShell, set `$env:CUDA_VISIBLE_DEVICES='-1'` and run `uv run --no-sync python -m go_study.cpu_readout`. The [check](../../src/go_study/cpu_readout.py) saves full inputs and outputs in a separate local journal. It does not regenerate the explanation, replay network predictions at other search nodes, train a model or test playing strength.
