# Can a general language model learn Go from its own games?

**Literature review · 26 December 2026 · Before study results**

The closest studies answer different parts of the question. [Guo et al.](https://arxiv.org/pdf/2403.05632#page=14) put a language model inside search on 5×5 Go. [KataGo-LLM-Team](https://github.com/BrightonLiu-zZ/KataGo-LLM-Team/blob/81649b8ba26a88cfdbea7afb3ad771734e7eaf93/docs/EXP06-EVIDENCE.md#L377-L389) trained Qwen with expert help and measured complete 9×9 games. [MiniZero](https://arxiv.org/pdf/2310.11305#page=5) trained specialist networks by self-play on that board. **I found no study in this search that combined a pretrained Qwen3.5-0.8B player, its own tree-search targets and game outcomes, and a paired before/after test of its moves without search.** That leaves a testable question, with no claim of priority.

Read the [state-of-the-art review](state-of-the-art-review.md) for what strong Go systems achieved and which resources are reusable. The [methods review](standardized-methods-review.md) translates the evidence into proposed tests. All reported scores below come from external sources. Checks of public files concern those releases alone.

## What “self-play” means here

A player generates positions by playing both sides. At each position, Monte Carlo tree search (MCTS) tries possible continuations. The resulting move distribution teaches the model which moves to prefer. When the game ends, the result teaches it to estimate which side will win. In the proposed **pure** condition, neither a stronger engine nor an archive of games supplies either training signal during Go adaptation. The original pretraining corpus could already contain Go.

**The specialist precedent.** In [Silver et al., AlphaGo Zero, pp. 355–358 and Methods](https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/nature-go.pdf#page=5), the 40-block model learned from 29 million self-play games in 40 days. In the paper's internal 19×19 tournament, the network choosing moves directly scored 3,055 Elo and the player using search scored 5,185. Elo expresses relative strength within a comparison pool. This gap motivates testing the same weights twice. It gives no numerical prediction for Qwen. The separate three-day experiment used 20 blocks and 4.9 million games.

[AlphaZero, pp. 3–4](https://arxiv.org/pdf/1712.01815#page=3) simplified that loop. It used the current weights for play, allowed draws and omitted the symmetry operations that AlphaGo Zero applied to training and search. A comparison that promotes only winners, selects the best checkpoint retrospectively or averages rotations at test time measures a different procedure. Use the fixed final checkpoint for the main study.

### Looking ahead with fixed language-model weights

[Guo et al., §6, pp. 13–15](https://arxiv.org/pdf/2403.05632#page=13) sampled 20 move suggestions per state at temperature 0.7 and used them to narrow the tree. In MiniGo, 5×5 games were short enough to use terminal outcomes. The language model served as a critic in full chess. A simulation count in this design does not specify how many language-model samples were needed.

Against a fixed 1,000-simulation MCTS opponent, the [Table 3](https://arxiv.org/pdf/2403.05632#page=15) mean Black-minus-White territory differences were −8.0 for the LLM alone, +1.3 for 50-simulation MCTS, +11.9 for language-guided search at 50 simulations and +9.5 for ordinary MCTS at 10,000. Each method played 20 games as Black only. These are point margins. The study leaves uncertainty about color, runtime and the benefit after removing search. Its [theory and assumptions](https://arxiv.org/pdf/2403.05632#page=7) concern a pruned tree and a discounted objective. They give no guarantee for a learning player using a short, undiscounted Go search.

### Training Qwen to finish small-board games

The [Qwen3-8B project release](https://huggingface.co/brightonliuzZ/qwen3-8b-go-v6b) and [experiment log](https://github.com/BrightonLiu-zZ/KataGo-LLM-Team/blob/81649b8ba26a88cfdbea7afb3ad771734e7eaf93/docs/EXP06-EVIDENCE.md#L285-L301) provide a particularly close engineering comparison. The authors played 50 games against each opponent with alternating colors, komi 7 and [GNU Go as the Chinese-rules referee](https://github.com/BrightonLiu-zZ/KataGo-LLM-Team/blob/81649b8ba26a88cfdbea7afb3ad771734e7eaf93/src/eval/ladder.py#L65-L86). Komi is the number of points added to White's score. A draw earns half a point.

| Reported checkpoint | Random | GNU Go, level 1 | GNU Go, level 10 | Forced passes in 150 games |
|---|---:|---:|---:|---:|
| Project baseline | 12% | 0% | 0% | 1,063 |
| v5c, [expert-informed reward](https://github.com/BrightonLiu-zZ/KataGo-LLM-Team/blob/81649b8ba26a88cfdbea7afb3ad771734e7eaf93/src/model_training/reward_v5.py#L90-L145) | 56% | 0% | 0% | 526 |
| [exp06b, supervised training](https://github.com/BrightonLiu-zZ/KataGo-LLM-Team/blob/81649b8ba26a88cfdbea7afb3ad771734e7eaf93/docs/EXP06-EVIDENCE.md#L377-L389) | 100% | 28% | 17% | 0 |
| [exp06c2, further reinforcement learning](https://github.com/BrightonLiu-zZ/KataGo-LLM-Team/blob/81649b8ba26a88cfdbea7afb3ad771734e7eaf93/docs/EXP06-EVIDENCE.md#L513-L537) | 100% | 22% | 28% | See log for partial diagnostics |

The random opponent missed weakness against both engine settings and later reached a ceiling. [The evaluator](https://github.com/BrightonLiu-zZ/KataGo-LLM-Team/blob/81649b8ba26a88cfdbea7afb3ad771734e7eaf93/src/eval/ladder.py#L166-L190) forced a pass after a missing or illegal move, or if its [enabled eye guard](https://github.com/BrightonLiu-zZ/KataGo-LLM-Team/blob/81649b8ba26a88cfdbea7afb3ad771734e7eaf93/docs/EXP06-EVIDENCE.md#L307-L310) vetoed a legal move that jeopardized the group's survival. Forced passes therefore measure several kinds of rejection. Restricting Qwen to legal choices removes failures caused by malformed text. Count voluntary passes separately. These project records do not isolate the effect of any single training step.

The authors [withdrew their first probe results](https://github.com/BrightonLiu-zZ/KataGo-LLM-Team/blob/81649b8ba26a88cfdbea7afb3ad771734e7eaf93/docs/EXP06-EVIDENCE.md#L317-L331) after finding 398 training examples built from boards in the evaluation pool. The identifiers had changed. The replacement split held out 232 games comprising 2,397 positions. Compare board contents, histories and symmetry classes in addition to game identifiers.

## What language models have learned about Go

The central question is whether a small Qwen model can **play stronger complete games after training on its own search decisions and game outcomes**. The cleanest measurement is to turn search off at evaluation and compare the trained player with its own starting checkpoint. Playing the same checkpoints with search measures another effect, the benefit of looking ahead at decision time.

The literature gives good reasons to separate these questions. A model can reproduce plausible openings, predict a board after a capture, or agree with a strong engine about a move. Each skill can help a player. Only games against opponents test how those decisions add up once the model must live with its earlier mistakes.

### Learning from recorded games and expert analysis

**The Go Transformer.** Ciolino, Kalin and Noever fine-tuned GPT-2 on 56,638 championship game records in Smart Game Format (SGF), a text notation for moves and metadata. They sampled continuations of up to 1,024 tokens and inspected generated 19×19 games. The examples show alternating colors and a preference for corners over edges in the opening. The authors also describe malformed records and put the coherent part of most openings at 30–50 moves. They report no tournament against independent opponents. Their examples establish a precedent for adapting pretrained text models to Go notation while leaving playing strength open. [Methods and results, pp. 2–4](https://arxiv.org/pdf/2007.03500#page=2)

**Mastermind-Go.** Wang and colleagues used a text grid, marked recent moves and trained Llama 2 7B on board transitions, KataGo evaluations of moves from engine games, and explanations from Go books. The language model learned offline. KataGo generated the self-play. The paper describes eight A100 GPUs and rank-32 low-rank adaptation (LoRA), which trains small additions to existing weight matrices. [Training procedure, §§4–5](https://arxiv.org/pdf/2503.13980#page=5) · [Data collection, Appendix A.2](https://arxiv.org/pdf/2503.13980#page=12) · [Hyperparameters, Table 9](https://arxiv.org/pdf/2503.13980#page=16)

For a supplied move, the entire resulting board had to be correct. The single-task model reached 99.44% accuracy and the multitask model reached 96.08%. The multitask model had the smaller mean absolute error in point lead, 1.74 versus 1.80 points. These are separate models and tasks. The competitive win rates in the preceding table apply to the card game Doudizhu. The authors restricted Go evaluation to proxy tasks. [Table 3, §5.2](https://arxiv.org/pdf/2503.13980#page=7) · [Scoring definitions, Appendix A.3](https://arxiv.org/pdf/2503.13980#page=14)

The public release has a different scale. [Table 8](https://arxiv.org/pdf/2503.13980#page=14) lists 150,000 transitions, 138,693 analyses and 1,503 explanations. The [Hub split counts](https://datasets-server.huggingface.co/size?dataset=OpenDILabCommunity%2FMasterMind) total 50,000, 51,367 and 501 respectively across training and test. The [repository summary](https://github.com/opendilab/Mastermind/blob/3aaa82a4f76b7ee9b214cd38d67cb4ddf13e98be/README.md#L64-L70) combines numbers from different Table 3 rows. Its [Go metrics function](https://github.com/opendilab/Mastermind/blob/3aaa82a4f76b7ee9b214cd38d67cb4ddf13e98be/metrics.py#L4-L43) returns only two error measures. The [released data](https://huggingface.co/datasets/OpenDILabCommunity/MasterMind/tree/ba6263616a517f8a0db60c8cc9acb9ba9a947bd8/go) and example code therefore support a partial reproduction.

### LoGos and the role of a teacher

Ma and colleagues trained Qwen2.5 models at 7B and 32B on 19×19 Go. They sampled over ten million positions from more than five million games by strong amateurs and professionals. KataGo supplied candidate moves, continuations and numerical assessments. The first supervised stage mixed structured examples with about 100,000 commentaries and general reasoning data. Group Relative Policy Optimization (GRPO) then compared sampled answers to the same position using KataGo's move rankings and win estimates. The reward came from an expert evaluating individual decisions. The learner did not need to finish a game to obtain that reward. [NeurIPS 2025 paper, §§2.1–2.4](https://proceedings.neurips.cc/paper_files/paper/2025/file/87e4f12ba93d03011deb2a9d15535045-Paper-Conference.pdf#page=3)

**What improved.** KataGo-Bench-1K accepts any move in the annotated candidate list. On the paper's 1,000 positions, Table 1 gives the following match rates. [Benchmark definition and results, pp. 6–7](https://proceedings.neurips.cc/paper_files/paper/2025/file/87e4f12ba93d03011deb2a9d15535045-Paper-Conference.pdf#page=6) · [Released matching logic](https://github.com/Entarochuan/InternGo-LoGos/blob/4c19eb5578fd7fba0f098cc6dc7d2e97313fa0cf/KataGo-Bench-1K/GO_ELO/KataGo-Eval.py#L176-L208)

| Model size | Qwen2.5 Base | Qwen2.5 Instruct | LoGos |
|---|---:|---:|---:|
| 7B | 1.4% | 8.0% | 88.1% |
| 32B | 1.5% | 6.8% | 88.6% |

The model can receive full credit for a move the engine ranks below its first choice. The paper also reports games, including a 58% win rate against Golaxy-GiantElephant, and a correlation of 0.92 between benchmark scores and Elo, a rating of relative strength from tournament results. Figure 1 gives no per-opponent game counts, and the authors report no error bars. The correlation across selected players supports using candidate agreement as a diagnostic. It does not convert an agreement percentage into a win probability or establish a human professional rank. [Figure 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/87e4f12ba93d03011deb2a9d15535045-Paper-Conference.pdf#page=2) · [Checklist, item 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/87e4f12ba93d03011deb2a9d15535045-Paper-Conference.pdf#page=16) · [Appendix C.1](https://proceedings.neurips.cc/paper_files/paper/2025/file/87e4f12ba93d03011deb2a9d15535045-Paper-Conference.pdf#page=22)

**What transfers to this study.** Adding a rendered board to the move history reduced the drop in accuracy late in the game. Starting GRPO without the mixed supervised stage left the tested instruction and distilled models below the authors' beginner reference on candidate agreement. Those runs still received expert rewards, and their starting checkpoints differed. They leave open how far a board representation, exact legal moves and rewards from completed games can take small Qwen models on their own. [§§3.3–4.3, Figures 6, 8 and 9](https://proceedings.neurips.cc/paper_files/paper/2025/file/87e4f12ba93d03011deb2a9d15535045-Paper-Conference.pdf#page=7)

#### Reproduction checks for LoGos

| Item | Published experiment | What the public artifacts support |
|---|---|---|
| Starting weights | [§3.1](https://proceedings.neurips.cc/paper_files/paper/2025/file/87e4f12ba93d03011deb2a9d15535045-Paper-Conference.pdf#page=6) names Qwen2.5 Base at both sizes. | The [released 7B card](https://huggingface.co/YichuanMa/LoGos-7B/blob/7e3f1e7919467fc278646d8803fa1d9ebbb32e9d/README.md) names Qwen2.5-7B-Instruct as its parent. The metadata alone cannot resolve which checkpoint produced the paper's scores. |
| Training resources | [Appendix B.1](https://proceedings.neurips.cc/paper_files/paper/2025/file/87e4f12ba93d03011deb2a9d15535045-Paper-Conference.pdf#page=21) reports 32 A800 GPUs for 7B and 64 GPUs for 32B, GRPO batches of 64, 16 samples per position and an 8,192-token response limit. | The [demo script](https://github.com/Entarochuan/InternGo-LoGos/blob/4c19eb5578fd7fba0f098cc6dc7d2e97313fa0cf/RL_utils/Go_train_demo.sh#L16-L60) sets eight GPUs, a batch of 256, 16 samples and a 4,096-token limit. The [release inventory](https://github.com/Entarochuan/InternGo-LoGos/blob/4c19eb5578fd7fba0f098cc6dc7d2e97313fa0cf/README.md#L36-L50) links 100K supervised examples and a 1K GRPO sample. |
| Reward | [Equation 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/87e4f12ba93d03011deb2a9d15535045-Paper-Conference.pdf#page=6) groups ranks 1, 2–3 and 4–10. | The [released scorer](https://github.com/Entarochuan/InternGo-LoGos/blob/4c19eb5578fd7fba0f098cc6dc7d2e97313fa0cf/RL_utils/Go_reward.py#L124-L165) separates the best move, other candidates above 90% of the best win estimate and the remaining candidates. Reproducing the equation and running the demo are different experiments. |

**Data check.** Counting nonempty JSON records in the [pinned evaluation file](https://github.com/Entarochuan/InternGo-LoGos/blob/4c19eb5578fd7fba0f098cc6dc7d2e97313fa0cf/KataGo-Bench-1K/GO_ELO/KataGO-1k-eval/eval-files/KataGO-Bench-1k-eval.jsonl) gives 968 distinct move histories. Of these, 954 have ten candidates, ten have nine and four have eight. Comparing each ordered `board_moves` list with the 1,000 `former_moves` lists in the [GRPO demo](https://huggingface.co/datasets/YichuanMa/Go-GRPO-1K/blob/df23de6fb90b73e9ea16dd5a65d8c56c5b537165/GRPO_demo_1K.jsonl) gave zero exact matches. Repeating the comparison over all eight rotations and reflections also gave zero matches. Each set kept its original number of distinct histories. Shared games at different move numbers, different paths to the same board and the full training corpus remain unchecked. Keep the published denominator separate from any rerun on this release.

<details>
<summary>Reproduce the release check with the two linked JSONL files and Python</summary>

Save both files under their original names in one directory. The script compares the complete ordered sequence, skipping the letter I in Go coordinates. It assumes the point moves found in these two revisions. A single transformation applies to every move in the game.

```python
import json
from collections import Counter
from pathlib import Path

def read(name):
    lines = Path(name).read_text(encoding="utf-8").splitlines()
    return [json.loads(s) for s in lines if s.strip()]

def canonical(moves):
    cols = "ABCDEFGHJKLMNOPQRST"
    xy = [(cols.index(m[0]), int(m[1:]) - 1) for m in moves]
    assert all(0 <= y < 19 for x, y in xy)
    views = []
    for _ in range(4):
        views.extend([tuple(xy), tuple((18-x, y) for x, y in xy)])
        xy = [(18-y, x) for x, y in xy]
    return min(views)

bench = read("KataGO-Bench-1k-eval.jsonl")
demo = read("GRPO_demo_1K.jsonl")
print(len(bench), len(demo), Counter(len(r["candidates"]) for r in bench))
for key in (tuple, canonical):
    a = {key(r["board_moves"]) for r in bench}
    b = {key(r["former_moves"]) for r in demo}
    print(len(a), len(b), len(a & b))
```

</details>

### What a correct answer about the board establishes

**A one-stone change can reverse a tactic.** An *atari* leaves an opposing group with only one adjacent empty point, or liberty. Whether the opponent ought to answer depends on what that group is worth. Chen, Deng and Paullada adapted LoGos-7B with four-bit LoRA for two epochs on 9,398 examples, reporting about four hours on a 24 GB RTX 4090. They built 1,000 pairs of positions differing by the location of one stone and 500 additional positions where an opponent could profitably ignore the threat. Final reference analyses used KataGo with 1,000 visits per query on 19×19 boards, Chinese rules and 7.5 points of compensation for White. [Construction and training, Appendices A–C](https://arxiv.org/pdf/2610.22953#page=6) · [Evaluation set](https://github.com/Iskar-Deng/atari-sente-eval) · [Training configuration](https://github.com/Iskar-Deng/atari-sente-eval/blob/5d05d484611121863e1e996532131a3dfbde37d4/config/fine_tuning.json)

The adapted model identified the changed move as atari in the first position and non-atari in the second in **14.6% of pairs**. It correctly labeled an unchanged non-atari comparison move in both positions in 91.8% of pairs. For the move whose value changed, 88.8% of the model's clear cross-position preferences agreed with KataGo, but only 11.6% of pairs qualified as clear because the two predicted win rates had to straddle 50%. Reporting that accuracy without its coverage would hide most of the examples. The authors tested one adapted model, so the results do not isolate the effect of terminology training. [Tables 2–5 and limitations](https://arxiv.org/pdf/2610.22953#page=4)

**An exact checkpoint precedent.** The independent [GoQueen static question-answering release](https://huggingface.co/goqueen-collab/goqueen-qwen3.5-0.8b-static-qa-v3) used the post-trained Qwen3.5-0.8B text decoder. Both Qwen and KataGo were frozen. A trainable connection supplied features from four KataGo layers, with 7,998,088 trainable parameters across that connection, position encoding and added tokens. After 26,400 updates in this phase, the selected checkpoint answered 128 of 128 atari questions correctly but listed all liberties correctly in only 36 of 128 cases. These are validation counts on different questions from Chen et al.'s paired test. The authors used validation for checkpoint selection and left the reserved test unevaluated. The model requires engine features at inference and provides no measure of unaided match strength. [Release record](https://huggingface.co/goqueen-collab/goqueen-qwen3.5-0.8b-static-qa-v3/blob/c5a82f53a46d8c414b519adca9145bc7cf283ad9/release.json) · [Validation counts](https://huggingface.co/goqueen-collab/goqueen-qwen3.5-0.8b-static-qa-v3/blob/c5a82f53a46d8c414b519adca9145bc7cf283ad9/validation.json)

**Similarity to an expert move.** Li et al. compared how candidate moves changed a frozen KataGo network's internal representation of a board. Across 680 positions from five professional games, the median within-position rank correlation between this similarity and physical distance from the expert move was −0.19. The authors excluded 15 positions with ko that failed replay checks. This is a useful warning against grading nearby moves as partial successes. Similarity to one expert's move leaves its playing value unresolved. [TReC, §§3–6](https://arxiv.org/pdf/2611.17781#page=3) · [Replay exclusions, Appendix A](https://arxiv.org/pdf/2611.17781#page=6)

### Complete games on 9×9 in GoBench

Roland Gao's [GoBench preprint](https://rolandgao.com/papers/gobench/gobench.pdf#page=2) uses color-swapped pairs, seven points for White, and strict Tromp–Taylor area scoring. Two passes end play and stones still on the board count, even if an expert could capture them later. Positional superko forbids recreating an earlier arrangement of stones by placing a stone. Players saw a board, recent moves and a legal-move list. An invalid language-model answer triggered a retry. This differs from filtering illegal moves out of a probability distribution before the model acts. [Rules and prompt, p. 3](https://rolandgao.com/papers/gobench/gobench.pdf#page=3)

The paper reports 320,000 games to calibrate its engine ladder and 14–30 games per API configuration. The highest rated tool-free entry, GPT-6 Astra at maximum effort, scored 2,568 ± 140 Elo over 30 games. The fast KataGo policy reference scored 3,332 ± 32. The intervals are approximate 95% intervals conditional on an initial rating fit, with the random player fixed at zero. They describe this opponent pool and rating procedure. Our fixed-panel match percentages have no direct conversion to those Elo values. [Table 1](https://rolandgao.com/papers/gobench/gobench.pdf#page=4) · [Estimation and matchmaking, Appendices B–D](https://rolandgao.com/papers/gobench/gobench.pdf#page=9)

With coding tools and two hours to prepare, the GPT-6 Astra agent reached 3,563 Elo in Figure 4. The agent could write and run a Go engine, including tree search, and retain files while its language-model weights remained fixed. Evaluation allowed coding tools and capped each game at 30 minutes. This measures a player's ability to build and use tools. Weight updates followed by tool-free play remained a proposed experiment. [§§3.2–3.3](https://rolandgao.com/papers/gobench/gobench.pdf#page=5) · [§5](https://rolandgao.com/papers/gobench/gobench.pdf#page=7)

Two details matter for reuse.

- **Referee independence.** Gao found that the Go Text Protocol interface could accept repetitions forbidden by the rules. Some weaker engine checkpoints also passed before removing opposing stones. The [legality checker](https://github.com/RolandGao/gobench/blob/ed7d369ef524bf946943670ad542c125e32c5c8e/gobench/go_rules.py#L24-L106) independently checks history, while the [game controller](https://github.com/RolandGao/gobench/blob/ed7d369ef524bf946943670ad542c125e32c5c8e/gobench/game_engine.py#L451-L496) delegates final scoring to KataGo. An independent primary panel therefore also needs its own scoring checks. Inspect replayed scores, early passes and results by color before attributing a gain to tactics. [Figure 5 and discussion](https://rolandgao.com/papers/gobench/gobench.pdf#page=6)
- **Versioning.** [Appendix C](https://rolandgao.com/papers/gobench/gobench.pdf#page=10) counts 420 language-model games. The [repository's paper-data extractor](https://github.com/RolandGao/gobench/blob/ed7d369ef524bf946943670ad542c125e32c5c8e/analysis/extract_paper_results.py#L483-L493) expects a snapshot with 270 complete games, and the [live leaderboard](https://rolandgao.com/blog/gobench/) continues to change. The figures above come from the linked PDF. A rerun needs the matching game records and rating fit.

## Evidence from other tasks

**Choice of output layer.** [Carta et al., Appendix B.3, Figs. 7–12](https://proceedings.mlr.press/v202/carta23a/carta23a.pdf#page=17) compared pretrained language outputs, fresh action heads and several random initializations in a navigation environment. A pretrained Flan-T5 using its language outputs learned fastest in their comparison. The task used meaningful action words. With arbitrary single-token move codes in Go, the outcome could differ. This motivates comparing the interfaces and auditing the code assignment before training.

**Cost of planning.** [Schultz et al., §§2–4 and Table 4](https://arxiv.org/pdf/2412.12119v3#page=25) trained a 2.7B decoder from random initialization on engine-labeled chess, Chess960, Connect Four and Hex. In chess, adding external search raised the authors' rating from 1,367 without search to 1,435 at 100 simulations and 1,707 at 2,000. Mean search times were 39.82 and 729.23 seconds. The authors caution against inferring blitz strength. Compare wall time alongside simulations and use paired openings with colors exchanged. [Tables 1](https://arxiv.org/pdf/2412.12119v3#page=9) [and 3](https://arxiv.org/pdf/2412.12119v3#page=21)

**Where the engine runs.** [GoodStartLabs' joint chess and Go model](https://huggingface.co/GoodStartLabs/latent-graft-chess-go-qwen3-1.7b/blob/main/README.md) projects hidden features from a frozen game engine into continuous inputs for Qwen3-1.7B. Both this model and GoQueen depend on engine activations at inference. In the proposed study the teacher supplies training targets only. Qwen receives the same board interface throughout.

## What would distinguish the explanations?

| Observation in the proposed study | Supported interpretation | What would remain unresolved |
|---|---|---|
| The trained model improves when picking moves directly. | The entire training procedure improved play on the fixed panel. | The contribution of search-generated labels versus outcomes alone needs a further ablation. |
| Only scores with search improve from start to finish. | Training improved the combined player and search procedure. | Direct play may still be stronger in absolute terms. |
| A given checkpoint scores higher with search than without it. | Looking ahead helps that checkpoint on this panel. | The difference alone tells us nothing about learning over time. |
| Base outperforms a random backbone with the same adaptation method. | The released weights offer an advantage at the chosen budget. | Prior exposure to Go, general representations and optimization effects are entangled. |
| The post-trained model starts and finishes ahead but gains less. | Starting strength and learning gains rank the checkpoints differently. | A smaller gain could reflect less room to improve or differences in learning. |
| A teacher helps after the first block but the gain disappears. | Early training accelerated performance on this panel. | Durable improvement at the final budget would need its own evidence. |

## How the evidence was selected

This is a targeted narrative review. Searches covered proceedings, arXiv, OpenReview, SciSpace, GitHub, Hugging Face, Kaggle, library documentation and Go practitioner discussions. Search families included *Go / Baduk / Weiqi + Qwen / LLM + self-play / MCTS*, *9×9 / 7×7 + AlphaZero / Gumbel / low simulations*, *KataGo + policy targets / analysis / komi*, and *reinforcement learning + seed sensitivity / paired evaluation*. Follow-up checks used paper references, released data, source files and model cards. Queries returned overlapping records. No exhaustive coverage or pooled effect estimate is claimed.

Priority went to complete Go games, then directly relevant rule, evaluation and training experiments. Position-level tasks and cross-game results are identified separately. Community scores are author reports. Algorithm names alone did not establish equivalence. Five-in-a-row games, unrelated software named Go and generic language-reasoning search were excluded from the Go evidence.

**Reading coverage.** The full texts, including available appendices, were examined for AlphaGo Zero, AlphaZero, Gumbel planning, Guo et al., The Go Transformer, Mastermind, LoGos, Chen et al., TReC, GoBench, MiniZero, ResTNet, RGSC, KataGo, SAI, QZero and [LoRA](https://arxiv.org/pdf/2106.09685v2). The [specialist review](state-of-the-art-review.md) and [methods review](standardized-methods-review.md) link the papers and sections used. For Schultz et al. the main text and methods appendices were read and long game records sampled. For Carta et al., statistical and research guides, software and community projects, checks focused on the relevant sections, tests and artifacts. No external model result was reproduced by running a player.

## Follow-up on passing · 27 December 2026

**Added during pilot training.** After the [second-pass analysis](reviews/10-development-values.md#one-change-per-game--0059-utc), I read [Wang et al., *Adversarial Policies Beat Superhuman Go AIs*](https://arxiv.org/pdf/2211.00241v4), including the appendices. Their [scripted Go baselines](https://arxiv.org/pdf/2211.00241v4#page=36) end play when the opponent has passed and a reply of pass guarantees a win. They apply this rule during games. We check the first such opportunity in a recorded game and keep the original score for every official comparison. The reply ends the game immediately, so no prediction of later moves is needed. Changing other games in the same [inference batch](reviews/13-batch-timing.md) could still change a fresh run.

This rule is narrower than forbidding early passes. Wang et al. give a [mutual life example](https://arxiv.org/pdf/2211.00241v4#page=18) where forcing another placement can lose stones. Their [scoring convention](https://arxiv.org/pdf/2211.00241v4#page=14) also permits an additional end condition and clears some stones before counting. We use the [strict terminal board](reviews/14-drawn-games.md). A missed winning reply is verifiable under these rules. A first pass alone does not establish a mistake, and this analysis cannot identify what Qwen understands about Go.

## After the pilot loss · learning to pass and evaluating leaves

A [Leela Zero discussion](https://github.com/leela-zero/leela-zero/issues/152) records consecutive passes very early in self-play. It also distinguishes passing while behind from ending a won game. This is a useful failure example, with no controlled evidence for a particular fix. We therefore separate [selected pass targets](experiments/dev-pilot-post-A-02/training-passes.md), [known second-pass wins](experiments/dev-pilot-post-A-02/values.md) and [wins in actual matches](experiments/head-to-head/experiment.md).

I read [Hui Wang, Mike Preuss and Aske Plaat, *Adaptive Warm-Start MCTS in AlphaZero-like Deep Reinforcement Learning*](https://arxiv.org/pdf/2105.06136v1), including its experiments and discussion. In [§3.3, equation 4](https://arxiv.org/pdf/2105.06136v1#page=3), a weighted average combines a rollout result with a network evaluation at a leaf. In [algorithm 2](https://arxiv.org/pdf/2105.06136v1#page=4), competition between players informs when to discontinue the enhancement. Their small-board experiments concern Connect Four, Othello and Gobang. The pattern varies by game, with weaker evidence in Gobang. The work motivates testing whether a weak value predictor limits the first search targets. It does not show that mixing in random rollouts improves Go or that our pilot failed for this reason. We have kept that intervention out of the [checkpoint comparisons](reviews/17-recovery-matches.md).

## Evidence from small-board Go with archived self-play states

[Trudeau and Bowling, AAMAS 2023](https://arxiv.org/pdf/2302.12359v2) study Go-Exploit. I read the full text, figures, pseudocode and hyperparameter tables. Instead of always starting from an empty board, their training actors sometimes replay the moves leading to an earlier state and generate a fresh continuation. The archive can contain states actually reached in play or states encountered in search. It is separate from the learner's replay buffer. See the [archive sampling and storage](https://github.com/alextrudeau/go_exploit/blob/e24c0038ffaf5bd2af07b4c8eb05485296ae82e0/open_spiel/algorithms/alpha_zero_torch/alpha_zero.cc#L98-L145), [restored action sequence](https://github.com/alextrudeau/go_exploit/blob/e24c0038ffaf5bd2af07b4c8eb05485296ae82e0/open_spiel/algorithms/alpha_zero_torch/alpha_zero.cc#L544-L554) and [learner](https://github.com/alextrudeau/go_exploit/blob/e24c0038ffaf5bd2af07b4c8eb05485296ae82e0/open_spiel/algorithms/alpha_zero_torch/alpha_zero.cc#L1174-L1181).

In their [9×9 experiment](https://arxiv.org/pdf/2302.12359v2#page=5), all four variants scored above half against their AlphaZero comparison at both head-to-head checkpoints. [Tables 2 and 3](https://arxiv.org/pdf/2302.12359v2#page=8) report lower value errors as well as differences in exploration settings. These are comparisons of tuned methods. Their [KataGo modifications](https://arxiv.org/pdf/2302.12359v2#page=6) were compared in Connect Four. Their [training setup](https://arxiv.org/pdf/2302.12359v2#page=12) uses a residual network, a replay buffer and 400 search iterations per move in Go. We cannot transfer their effect size to the [Qwen pilot](experiments/dev-pilot-post-A-02/experiment.md). Its sampling from visits continues beyond the opening, and opponents use the same search budget as the candidate in the [checkpoint test](reviews/17-recovery-matches.md).

The relevant question for Qwen is whether revisiting older, longer games can preserve useful training positions when current self-play becomes short. A future test would need the original history for the repetition rule, separate accounting of forced prefixes, and new terminal outcomes for the continuations. Our current models have no archive restarts. The [training-pass count](reviews/19-pass-targets.md) is descriptive.

## Chess transfer after the Go pilot

[Cross-game evidence and implementation comparison](reviews/21-chess-transfer.md) covers the full [Braun report](https://arxiv.org/pdf/2609.37447v1), the released chess search, and Leela Chess Zero. The timing, architecture and opponent scale differ sharply from our setup. The relevant tests concern coverage of alternative moves, fidelity after weight export and the relationship between fitting self-play and winning against a fixed opponent.

Two Qwen chess releases use additional supervision. [GL3MON](https://huggingface.co/GL3MON/Qwen3.5-2B-chess-rl-grpo/blob/2f78669897ca4405e3f64acff59d17a6cc35af59/README.md) describes a supervised starting point and Stockfish move rewards. [Knight School](https://huggingface.co/nikext/knight-school-qwen3.5-2b-primer-m-grpo-sparse) describes rules, chess puzzles and engine-derived information. These are author reports. They inform the separate expert-assisted question, and give no evidence of improvement from pure Go self-play.

The closest small-budget failure case I found was [Lichtenberger's chess report](https://danny-397.github.io/reports/rl-chess-technical-report.html), sections 5.4–5.10. I read it in full and checked the [history-preserving rerun data](https://github.com/Danny-397/RL-Chess-Engine/blob/423c756471c670c177ddd9d9b0ef9de50867ef4c/docs/data/draw_contempt_2026-11.json). Reducing repetitions and changing the value labels did not restore the starting score against a random opponent. The section on cloning a game prompted an [independent Go check](reviews/25-chess-history.md). The chess rule for repetition, artificial move limit and material heuristics do not carry over to this experiment.

## Learning local patterns from small-board Go

[Silver, Sutton and Müller, IJCAI 2007](https://www.ijcai.org/Proceedings/07/Papers/170.pdf) learn shape features by temporal-difference learning. I read the full paper. Section 6 tests local binary patterns on 5×5, including a comparison of sharing across locations with location-specific weights. Sections 7–10 add board-size transfer, staged training and information about liberties, the adjacent empty points through which a connected group stays alive. Their larger-board evidence combines changes and has fewer games. Their move filter and evaluator also differ from ours. This motivates testing shared spatial features in Go if changing search is insufficient. It cannot establish that the current text decoder has learned them or that this modification would improve it.

## When chess models describe a move

I read [Hwang et al., Chess-R1, version 3](https://arxiv.org/pdf/2507.00726v3), including all ablations and qualitative examples. They train larger Qwen2.5 and Llama models with group relative policy optimization on chess puzzles. They report advantages in some settings for an expert's graded action value over exact answer feedback. Extra explanation training did not consistently improve the eventual puzzle scores. The [evaluation](https://arxiv.org/pdf/2507.00726v3#page=10) requires a whole reference solution sequence. Neither the action scores nor the puzzle metric correspond to our pure self-play win rate. Their [prompt ablations](https://arxiv.org/pdf/2507.00726v3#page=12) motivate showing the legal moves explicitly when asking a language model for a public recommendation. [Our game player](../src/go_study/model.py) instead masks impossible actions downstream. Even when a response gives the right move, a claim about a group of stones still needs checking against the actual board.

## Learning from the game and checking the words

The new language experiment draws on three full texts read with their appendices. [Schulman et al.](https://arxiv.org/pdf/1707.06347v2#page=3) derive a clipped objective for repeated minibatch optimization after policy sampling. The paper tests continuous control and Atari. It supplies the estimator, with no evidence about the optimal training rate for a language model that plays Go.

[Fu, Jiao and Anderson](https://arxiv.org/pdf/2612.06546v1#page=3) start with a chess-specialized language model and compare standard and tandem group-relative training. They check claims about the board separately from final answer accuracy. [Appendices B, F and G](https://arxiv.org/pdf/2612.06546v1#page=8) make the conditioning clear. The factuality sample contains puzzles successfully solved by all compared models. It is narrower than the exact-answer test set. The paired interval for the reported collaboration accuracy difference includes zero. We transfer the distinction between answer correctness and claim verification. Our player gets no expert answers, no puzzle training and no frozen writing partner.

[Parfenova](https://arxiv.org/pdf/2609.22245v1#page=4) compares board-only, masked, unmasked and mismatched explanations in chess. Raw text can reveal the chosen action directly. Changes in token preference under an explanation do not establish that the action is correct. The [appendix masking audit](https://arxiv.org/pdf/2609.22245v1#page=12) also cautions that surface rules leave clues. Our [separate probe](reviews/27-language-probe.md) therefore keeps advice from a fresh prompt distinct from the original action. For actual language play, hold the search fixed and change the preceding reason as a diagnostic. Report action sensitivity separately from factual accuracy and match results.

## Using words for AlphaZero's two outputs

[Silver et al.](https://arxiv.org/pdf/1712.01815#page=3) require a distribution over moves and a scalar expected outcome for tree search. Their algorithm does not require the policy and value to be words. [Leela Chess Zero](https://lczero.org/dev/lc0/search/alphazero/) describes converting its win, draw and loss output to an expected score. [OpenSpiel](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/python/algorithms/alpha_zero/alpha_zero.py#L173-L233) separates stochastic self-play and noise-free evaluation. We use these interfaces to connect a causal language model to search. Our [two continuations of a generated reason](language-protocol.md) are an experimental choice. None of these sources establishes that a reason helps or that adapting a language decoder will beat its initial weights.

## AdamW for both language interfaces

[Loshchilov and Hutter, ICLR 2019](https://arxiv.org/pdf/1711.05101v3), Algorithm 2 and Appendix A, separate shrinkage from the gradient moments. Their main controlled experiments are on image classifiers. The learning-rate schedules and budget-dependent normalization in Appendices B–D offer possible later comparisons. Their results do not set an optimal Go learning rate. We reuse [the existing adapter configuration](../protocol/study.toml) and the [PyTorch parameterization](https://docs.pytorch.org/docs/2.16/generated/torch.optim.AdamW.html). The effective decay per step in that implementation includes the learning rate.

## Grounding chess and Go prompts

I read the complete [Dionisopoulos, Majamaki and Ammanabrolu workshop paper](https://lucasdino.github.io/assets/files/llm_chess_neurips_forlm_2025.pdf), including the study designs, limitations, evaluation tables and appendices. Their Qwen2.5 chess experiments found similar initial scores with three board encodings. They chose a diagram qualitatively and warn about a token boundary at the end of empty rows in [Appendix A](https://lucasdino.github.io/assets/files/llm_chess_neurips_forlm_2025.pdf#page=14). Their more important warning for this study is that strong single-move task performance can coexist with explanations judged inconsistent with the move and poor full-game results. The judge measured alignment, not causal reliance. Their data included engine labels, supervised learning and group-relative policy optimization. We transfer their checks, not their strength results. The [exact tokenizer test](../tests/test_go_explanation.py) and [full matches](language-protocol.md) address different questions.

## Variable-length language generation in independent searches

[Yu et al., OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu), [full paper](https://www.usenix.org/system/files/osdi22-yu.pdf), sections 3–6. Orca schedules work at iteration boundaries and batches selected operations across requests. The paper shows why finishing some answers early can waste capacity in a fixed batch. Its experiments use synthesized workloads, GPT-sized networks and A100 hardware. Its end-to-end throughput ratio is inapplicable to this laptop, the hybrid attention model, or a search in which each game must complete one leaf before requesting its next. The [controlled check](reviews/39-continuous-search.md) measures setup cost and numerical equality here. It does not measure a gain in Go strength.

## Discrete scores after a generated explanation

Read the methods, results and appendices of these three papers. Each answers a different design question. The comparison below is prospective for the written-score player after seeing earlier probability-player trajectories.

- [Zausinger et al., ICML 2025](https://proceedings.mlr.press/v267/zausinger25a.html), [paper, equations 1–6](https://arxiv.org/pdf/2411.02083v3#page=3), [pseudocode](https://arxiv.org/pdf/2411.02083v3#page=14). Normalizing the logits of numeric tokens alone gives a differentiable expectation over their values. An expectation equal to the label need not put any mass on that label. Their alternative for a one-hot target averages absolute distances to the target, and their experiments combine the numeric loss with ordinary cross-entropy. They study mathematics, regression and language benchmarks. We have no target digit for a move rating. Search provides a distribution over moves and the game provides a signed result. We use only the expectation as a derivative surrogate. Table A5 also cautions against claiming a universal win from a numeric loss across tokenizers.
- [Ruoss et al., NeurIPS 2024](https://arxiv.org/pdf/2402.04494v2#page=3), §§2–4 and [Appendix B.5](https://arxiv.org/pdf/2402.04494v2#page=19). Predicting Stockfish action values yields many more training labels per board than predicting a state value. The apparent advantage in tournament play largely disappears when matching the number of examples. Their value policy uses the mean of a categorical forecast. Section 4 describes losing an advantage when many moves have similar winning predictions, together with a Stockfish intervention. We keep the Go player free of expert overrides and report ties before and after search. Action preferences learned from visits do not estimate action values. Each played turn generates one policy target even though many digits are emitted.
- [Bengio, Léonard and Courville, 2013](https://arxiv.org/pdf/1308.3432v1#page=7), §§3–5 and Appendix A. Their straight-through estimator copies a gradient across an otherwise hard decision. Their analysis of an unbiased estimator applies to a different stochastic binary construction. We use a biased derivative with a deterministic categorical forward choice. Results on gated digit classification do not establish that it will work for Go.

The [prospective protocol](numeric-protocol.md) specifies how to test whether a written number format actually works, including the case where the decoder assigns every move the same digit.

## Sharing one frozen network across opponents

[Chen et al., Punica](https://arxiv.org/pdf/2310.18547v1#page=3), §§2–5 and 7, separate a shared pretrained projection from the low-rank updates for many requests. The serving experiments measure latency, throughput and resource use. Their results with Llama models and random adapter weights do not establish that adapter selection preserves playing strength. Our [evaluation design](reviews/45-evaluation-storage.md) must maintain two different players and a fixed training history for each game.

## Chess transfer after a proven loss received the most visits

I read both papers below in full, checked the code at the CrazyAra paper's reported revision and compared the claims with our [recorded Go searches](reviews/54-late-passes.md). These are two different interventions.

[Czech, Korus and Kersting](https://arxiv.org/pdf/2012.11045v1#page=5) describe a terminal solver for chess and crazyhouse. It distinguishes estimates from game-theoretic conclusions. A winning child for the opponent can be pruned. A losing child for the opponent suffices to prove a win. The [experimental section](https://arxiv.org/pdf/2012.11045v1#page=8) uses pretrained networks. Its improvement for combined planning changes does not measure isolated gains from training on new targets. The [source revision](https://arxiv.org/pdf/2012.11045v1#page=11) implements separate handling of [winning actions and known losses](https://github.com/QueensGambit/CrazyAra/blob/500da21e0bd9152657adbbc6118f3ebbc660e449/engine/src/node.cpp#L293-L324).

[West, Maire, Browne and Denman](https://arxiv.org/pdf/1903.12328v2#page=6) change which experiences train the network. They progressively include earlier parts of games in modified Racing Kings, a chess variant, and Reversi. They use random play in portions expected to be discarded and discuss its contribution to speed. [Figures 4–6 and discussion](https://arxiv.org/pdf/1903.12328v2#page=7) show early gains viewed by time and training steps, less separation by epoch and later convergence. Their use of a negative draw reward and selective draw retention does not carry into this study. Our [conditional replay experiment](terminal-protocol.md) keeps the actual signed rewards, all recorded games and search on every turn.
