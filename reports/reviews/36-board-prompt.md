# Board facts and recovery before the next primary launch

## Independent evidence

In the [sampled attempt](../../results/checks/language-sampling.json), compare the first prompt and the first completed response. The board contains only empty intersections. Qwen assigns blocks to both sides and mentions checkmate. A subsequent, different batch had unfinished responses when GPU allocation failed. The [trace check](../../src/go_study/az_greedy.py) decodes both completed and unfinished token lists. It rejects a changed starting adapter or completed update. The observed lengths of unfinished replies are lower bounds, not completed lengths. Sampling and greedy decoding used the same weights and an identical initial question. Neither yielded a completed turn.

[Appendix A of Reasoning Through Chess](https://lucasdino.github.io/assets/files/llm_chess_neurips_forlm_2025.pdf#page=14) identifies an inconsistent token boundary at the ends of diagram rows for other tokenizers. The [test here](../../tests/test_go_explanation.py) obtains the same token count for each possible final intersection and an independent newline with the pinned Qwen tokenizer. The suspected merge is absent for these probes. A chess instruction-tuning result does not transfer directly to pure self-play Go.

## Prospective change

Hypothesis for the [next development attempt](../runs.md#one-reason-and-one-move): an explicit description can elicit a first explanation without invented stones or an invented earlier move, and memory-aware generation can complete a searched turn. The first claim fails if that initial answer asserts that stones are present or either player already moved. Discussing a hypothetical move or compensation does not count. The second fails for this launch if another unrecovered failure prevents that turn. Neither result establishes learning. Preserve the [matched search and fresh-opening decision](../language-protocol.md#training-and-evaluation-commitments) regardless of prose quality. Changing both prompt and recovery prevents a clean causal comparison with the old run.

The [question](../../src/go_study/az_tokens.py) lists the current stones in [point coordinates](https://www.red-bean.com/sgf/go.html), the scoring rule, turn and preceding action. A point omitted from both lists is empty. A separate line preserves earlier boards by undoing changed intersections. The tests include a capture and a first pass. The question asks what to achieve and why, with no brevity instruction. It supplies no suggested move, winner, heuristic evaluation or future state. Qwen can still mistake a point code for a word. The full legal mask and exact result come from the [referee](../../src/go_study/go.py). Both policy and value still condition on the complete generated explanation. No example from a failed launch is used to update weights.

## Recovery review

The [memory method](35-decode-acceleration.md) removes ended rows. The [local store](../../src/go_study/decode_recovery.py) saves only a validated natural ending with an integrity check. Answer keys include the frozen model revision through the full configuration, the exact LoRA serialization, the seed and prompt. [Tests](../../tests/test_decode_recovery.py) change each input, corrupt a record and simulate interruption after one sibling finishes. A new process asks for the unfinished responses only. It still runs the two readouts and the full search. It cannot infer unobserved visits from a recovered answer. Training and evaluation roots are separate. The [independent reload probe](../../src/go_study/az_run.py) clears the store and reruns the questions.

There is no assurance that any single unbounded reply will fit on the device. Restart can change arithmetic when the batch shape changes, even with fixed random streams. Check the original token traces and report interruptions. A strong preference for passing may still make self-play degenerate. Report passes and searched results regardless of direction.

## Isolated runtime check

The [new timing report](../experiments/decode-check-compact/experiment.md) and [full timing record](../../results/checks/language-decode-compact.json) cover every active batch size permitted by this design without a concurrent study inference job. The original [acceptance rule](35-decode-acceleration.md) passed for the whole set. Enable each checked width with a runtime first-step guard on this backend. The check did not generate new moves or evaluate Go strength.
