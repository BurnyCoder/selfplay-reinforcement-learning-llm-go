# What survived the interrupted pilot?

**Independent engineering check · 27 December 2026.** A write failed at the end of a block of the post-trained development run. This analysis was added after the failure. It follows the [registered failure policy](../preregistration.md#decision-and-uncertainty) and does not change the study design. The pilot uses development randomness and has no weight in the primary test. [Progress](../progress.md) and [schedule](../runs.md) distinguish this work from registered training.

<!-- begin recovery -->
## Comparison of both attempts

A checkpoint write failed in block 2 of dev-pilot-post-A-02. We repeated 48 updates on the same positions in the same order. The highest-scoring legal move differed on 96 of 3,072 positions (3.125%). Only the resumed updates feed the next player. This measures sensitivity during training.

[Paired data](../../results/checks/pilot-recovery.json) · [Independent journal replay](../../results/checks/pilot-recovery-archive.json) · [Source comparison](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/compare/3d5a5d7d7af2a00071c429d1ab2d6ab2dca96005...3b3b97e7e172e78fc36351aee25b0498ae79d0a6)

![Differences in raw scores and legal choices by update](../../docs/assets/recovery.png)

| Absolute difference | First batch | Largest across batches | Last batch |
|---|---:|---:|---:|
| Logit | 0 | 0.530306 | 0.530306 |
| Value prediction | 0 | 0.143637 | 0.13574 |
| Cross-entropy | 0 | 0.013499 | 0.00516987 |
| Outcome MSE | 0 | 0.026693 | 0.00266397 |
| Summed loss | 0 | 0.0327191 | 0.00783348 |
| Gradient norm | 1.04904e-05 | 3.83325 | 0.094883 |

Both attempts started from the save after update 48. All predictions were identical on 1 of the 48 batches. The prediction rows show the largest absolute gap within each batch. The remaining rows compare batch summaries before taking an optimizer step. We reconstructed 96 retained updates on 6,144 positions with a maximum absolute loss discrepancy of 8.42e-07.

## What the restart cost

| Event | UTC |
|---|---|
| Started | 2026-12-26T23:13:30.778Z |
| Saved | 2026-12-27T00:08:32.234Z |
| Failed | 2026-12-27T00:15:10.275Z |
| Restarted | 2026-12-27T00:17:24.185Z |
| Restored | 2026-12-27T00:18:10.592Z |
| Committed | 2026-12-27T00:24:41.931Z |

From successful save to failed attempt took 398.041 s. The gap before starting again was 133.910 s and restoring took 46.407 s. These intervals add 578.358 s outside the retained trajectory. The next 391.339 s, through the new block event, cover the repeated optimization and save. Count this interval once. The event boundaries can differ slightly from synchronized block timings.

The last archived pre-failure sample at 2026-12-27T00:10:18.137Z measured 44.5043 Wh of cumulative whole-GPU energy. It omits the remainder of that process. The meter starts again after a restart. The last worker's estimate alone understates total energy. [Archived readings](../../results/progress.json).
<!-- end recovery -->

## What went wrong

The worker emitted the last optimizer metrics and entered [the block save](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/3d5a5d7d7af2a00071c429d1ab2d6ab2dca96005/src/go_study/training.py#L175-L193). The underlying [PyTorch write](https://docs.pytorch.org/docs/2.16/generated/torch.save.html) reported an iostream error during serialization. Removing the temporary file then raised a [Windows sharing violation](https://learn.microsoft.com/en-us/windows/win32/debug/system-error-codes--0-499-). That second exception obscured the original error in the live display. We retained the local traceback and reported the error classes without publishing private paths.

The source volume reported a filesystem warning. The failure might have arisen elsewhere in the I/O path. The observation establishes neither the cause of the failed write nor the identity of the process holding the file open. We preserved both previous recovery slots and copied the project state to another volume. We checked content digests and verified the pinned model snapshots and engine files against their upstream records. We did not attempt a [volume repair](https://learn.microsoft.com/en-us/powershell/module/storage/repair-volume?view=windowsserver2025-ps), which can take the volume offline.

## Could the replay count a batch twice?

The [training state](../../src/go_study/training.py) retains parameters, optimizer state, the random generators, the position offset, and the hashes of the games and selection. Recovery used the last successful save. The failed attempt produced logged predictions but did not commit the changed state. The [training trace](../../src/go_study/audit.py) cuts off events beyond the restored cursor, then takes the repeated updates from the new session. We compared the retained trajectory with a second extraction from the complete terminal transcripts. The [comparison](../../src/go_study/recovery.py) verifies the same ordered example IDs, literal boards and labels and independently recomputes each loss using the full legal mask and signed result. A separately named file holds only the discarded trace. [Replay instructions](../../docs/audit.md#verify-the-development-restart).

A model can produce the same loss on different inputs or different scores on the same inputs. Equality of the total loss alone would be a weak check. We report the largest differences in predictions and the number of changes to the first maximum among legal action scores. These measurements concern the network before each update, independent of the action selected during game collection. They do not compare two played games or measure how much a later search would compensate.

## Why did the trajectories diverge?

The first recorded differences in gradient norm precede the first differences in forward predictions. The input, optimizer and model code used for both attempts had identical sources. That evidence does not locate a particular kernel or rule out an unobserved implementation effect. [PyTorch's numerical accuracy note](https://docs.pytorch.org/docs/2.16/notes/numerical_accuracy.html) explains why reductions can produce different floating-point results. [Controlling randomness](https://docs.pytorch.org/docs/2.16/notes/randomness.html) discusses operations without guaranteed deterministic behavior. We had not required deterministic kernels. These are possible explanations. No causal attribution follows from this pair.

Treat the repeated batches as dependent observations in one development trajectory. We kept the resumed player regardless of the signs or sizes of the observed differences. No estimate here measures independent seed variance, match strength, or an effect of an alternative optimizer. The [predeclared matched runs](../preregistration.md) are still required.

## What changed for future workers?

The revised [snapshot writer](../../src/go_study/records.py) now owns a binary file handle so it can close it on either success or failure. It verifies the local archive using [Python ZIP member checks](https://docs.python.org/3/library/zipfile.html#zipfile.ZipFile.testzip) with [PyTorch's default CRC setting](https://docs.pytorch.org/docs/2.16/notes/serialization.html#torch.serialization.get_crc32_options), flushes to storage, replaces the target and updates the manifest. A cleanup error is attached to the original exception. [Filesystem operations](https://docs.python.org/3.12/library/os.html#os.replace) and [tests simulating write interruptions and silent corruption](../../tests/test_records.py) support these checks. If writing fails, stop and inspect the storage path. Archive validation cannot guarantee durable hardware, identical future optimization, or the absence of future interruptions.

We resumed before introducing this change. The running process therefore used the previously published writer. Subsequent processes use the revised writer. Native object recovery files remain private. Public players use [safetensors](https://huggingface.co/docs/safetensors/index). See also [paired replay tests](../../tests/test_recovery.py) and the [test inventory](../../results/checks/recovery-tests.json).
