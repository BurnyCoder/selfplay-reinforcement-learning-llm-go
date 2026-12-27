# Review of the checkpoint challenge before Base finishes

**27 December 2026.** The original [post-trained comparison](dev-pair-post-A-02.md) is known. Base is still playing its initial self-play games. No follow-up match has been observed. The code applies the [declared schedule](17-recovery-matches.md).

## Can the runner make a weak player look strong?

**Changing the opponent.** The [pair selector](../../src/go_study/challenges.py) reconstructs the development specification, reads both weight digests from the same verified source run and selects a particular training duration. The [common runner](../../src/go_study/head_to_head.py) checks file contents and instantiates separate players. An earlier export is labeled `first` even though the original player later received further training. No method is allowed to rename an inference-only change as learning.

**Changing the test.** The [fixtures](../../tests/test_challenges.py) check the same assignments and tie streams across the follow-ups. They reject mixing up the first and final exports, swapped opening sets, changes on resume, and reusing a holdout after failure. The original paired result was rechecked with the revised CPU verifier against the [published files](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/tree/c5f8e97d9ee0b47e4e021d1c04d64fc2d6710a73/runs/dev-pilot-post-A-02). It reproduced both outcomes. The [decision verifier](../../src/go_study/evaluation.py) checks both players' legal choices and visit budgets and independently scores games. Training overlap is recalculated through the particular export. It is not inferred from the name of the experiment.

**Cherry-picking.** A draw can move a points score above half without a majority of outright wins. The code uses only outright wins with search for qualification and preserves every earlier failure. The first qualifying candidate gets the reserved repeat, even if a later candidate has a higher score. Neither a large margin, an isolated color, nor a direct-play win can substitute for this criterion. Repetition on new openings is a check on opening dependence. A single training trajectory cannot support a population claim. The study bank stays unused.

**Executable checks.** The [full test record](../../results/checks/challenge-tests.json) covers the scripted end-to-end matches, the checkpoint selector and the dashboard. The [audit guide](../../docs/audit.md#follow-up-games) gives the read-only reproduction command for each release. Test fixtures never enter the results table.

**What remains uncertain.** The release checks cannot prevent latent familiarity with common positions from language pretraining. GPU batching can change floating-point ties after games diverge, as illustrated in the [pilot replay](13-batch-timing.md). A successful candidate might simply exploit one weak starting policy. Preserve the earlier fixed-opponent plan for a different check on transfer.
