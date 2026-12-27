# Why could Qwen lose to a uniform random bot?

[Raw match archive](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/blob/main/runs/dev-pilot-post-A-02/matches.jsonl.zst) · [Extract](../../../results/checks/uniform-opponent.json) · [Methods and checks](../../reviews/50-uniform.md) · [Script](../../../src/go_study/uniform_audit.py)

The earlier post-trained player lost all 8 searched games against a uniform random bot. Qwen passed on 201/270 turns with a choice (74.4%). The bot passed on 8/273 (2.9%). On Qwen’s exact positions, one independent uniform choice per turn would give 6.36 expected passes. Qwen was behind on the current area count for 173 passes. On 114 it could have captured a stone. Those counts can overlap.

| Qwen | W/D/L | Qwen passes | Bot passes | Expected on Qwen turns | Behind | Capture available |
|---|---:|---:|---:|---:|---:|---:|
| Start + search | 1/0/7 | 138/450 | 19/456 | 29.25 | 106 | 72 |
| Final + search | 0/0/8 | 201/270 | 8/273 | 6.36 | 173 | 114 |
| Start direct | 0/0/8 | 123/336 | 12/339 | 15.51 | 95 | 65 |
| Final direct | 1/0/7 | 144/207 | 8/210 | 4.61 | 123 | 73 |

Exclude the opening and forced passes. The bot and Qwen generally see different boards. Expected counts sum one divided by the number of legal actions at each of Qwen’s actual choices, including pass. This does not predict the number of passes in a new game. Behind uses the area score at that instant including komi. A capture need not be strategically good. The archived openings were used in both colors with the same opponent random streams. Turns within games are dependent. These post hoc checks do not establish how the new language player will perform.

## A known losing pass

Black was 5 points behind on turn 41. White had passed. Qwen assigned pass 98.58% before search. All 16 simulations tried pass. Every one correctly returned a loss. The old selection rule gave that loss and every untried move the same normalized value of zero. The prior then decided the choice. Black passed and lost with 42 legal placements available. Keeping all else fixed and using −1 for that loss makes the second simulation try H2. The eventual result is unknown.

![Actual ending and legal captures](../../../docs/assets/random-pass.png)

The older PUCT rule gave pass a score of +0.87142 on traversal two. Using the raw signed value changes its score to -0.12858. H2, the next highest prior (0.103%), scores +0.00183. The current AlphaZero search also tries H2 second on these frozen inputs. Neither calculation used the new language model or continued play.

Recompute with `uv run --no-sync go-study uniform-audit --folder PATH_TO_PILOT`.
