# What changes on a matched decision?

**27 December 2026 · descriptive analysis.** I inspected the [original post-trained matches](../experiments/head-to-head/experiment.md) before choosing this display. Base training had finished. Its first head-to-head batch was running and no completed batch had been reported. We use the first scheduled opening for illustration and all scheduled openings for the frequencies, including repeats. This is separate from the [criterion for a win](17-recovery-matches.md).

## Same input and different continuations

Every [scheduled opening](../../src/go_study/head_to_head.py) contains an even number of moves, so Black acts next. The matched pair swaps the trained and initial weights. On the first turn **both Black players receive exactly the same history**. We recover each Black player's actual policy, value, choice and full root statistics. Both use the same search budget without training noise, or both use direct play. Their streams for exact ties can differ across colors. We list ties in the detailed tables. Later positions, side-to-move values and eventual scores need separate interpretation. The two games have different White opponents. We cannot assign the final outcome to the first move.

The [search](../../src/go_study/search.py) applies a legal softmax. Direct play chooses a maximum probability, and PUCT evaluation chooses a maximum visit count. The mean backed-up return refers to the current player at this root, Black. A network value or a mean return is neither a calibrated probability of winning nor the exact score. The [training decisions](22-decisions.md) illustrate a different use of the same network with root noise. The [game rules](https://tromp.github.io/go.html) only certify the final score after two passes.

## Audit

The [reader](../../src/go_study/first_moves.py) checks the source archive digest, role, move, opening, legal set, budgets and selected action against the game record. It reuses the [full replay check](../../src/go_study/evaluation.py) for the actor, game and outcome. The [tests](../../tests/test_first_moves.py) include a differing policy and search choice, swapped roles, a corrupted value, invalid action counts and a missing record. Rebuilding the [original decisions](../../results/first-moves/dev-pair-post-A-02.json) from a signed-out [download](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/resolve/main/runs/dev-pilot-post-A-02/head-to-head.jsonl.zst) reproduced the vectors. This confirms the public archive contains the reported predictions. A CPU check of the records does not rerun inference.

[Reproduction commands](../../docs/audit.md#black-on-the-same-board) · [Paired histories](../experiments/head-to-head/experiment.md#black-on-the-same-board) · [Interactive comparison](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#headToHead).
