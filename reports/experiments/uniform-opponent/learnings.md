# What the uniform games show

The earlier post-trained player lost all 8 searched games against a uniform random bot. Qwen passed on 201/270 turns with a choice (74.4%). The bot passed on 8/273 (2.9%). On Qwen’s exact positions, one independent uniform choice per turn would give 6.36 expected passes. Qwen was behind on the current area count for 173 passes. On 114 it could have captured a stone. Those counts can overlap.

Black was 5 points behind on turn 41. White had passed. Qwen assigned pass 98.58% before search. All 16 simulations tried pass. Every one correctly returned a loss. The old selection rule gave that loss and every untried move the same normalized value of zero. The prior then decided the choice. Black passed and lost with 42 legal placements available. Keeping all else fixed and using −1 for that loss makes the second simulation try H2. The eventual result is unknown.

Exclude the opening and forced passes. The bot and Qwen generally see different boards. Expected counts sum one divided by the number of legal actions at each of Qwen’s actual choices, including pass. This does not predict the number of passes in a new game. Behind uses the area score at that instant including komi. A capture need not be strategically good. The archived openings were used in both colors with the same opponent random streams. Turns within games are dependent. These post hoc checks do not establish how the new language player will perform.

Simulation only. Keep the old board and prior. Give every newly evaluated nonterminal position the same hypothetical value for Black and equal move priors. Keep exact terminal scores. Under the new search rule, the losing pass can get at most 4 of 16 visits here. With neutral estimates it still leads 4 to 2. With estimates of a Black win, H2 leads 14 to 2. These are sensitivity checks. No new Qwen game was played.

[Raw match archive](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/blob/main/runs/dev-pilot-post-A-02/matches.jsonl.zst) · [Extract](../../../results/checks/uniform-opponent.json) · [Methods and checks](../../reviews/50-uniform.md) · [Script](../../../src/go_study/uniform_audit.py)
