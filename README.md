# Can Qwen learn Go by playing itself?

<!-- begin verdict -->
**Both trained pilots lost to their own starting models.** With equal search, post-trained Qwen lost all 32 games. Base Qwen won 11 and lost 21. **The new English-language player has no match result yet.**

Can Qwen get better at 9×9 Go by playing both sides, without expert games? We compare each trained player with **the same Qwen before Go training**. Each side gets 16 search simulations per move. The players swap colors on every opening. No searched head-to-head game ended in a draw. [Pilot match rules](reports/runs.md#head-to-head-priority) · [Language match rules](reports/language-protocol.md#question-and-decision)

| Qwen | Trained wins | Starting wins |
|---|---:|---:|
| [Post-trained](reports/experiments/head-to-head/experiment.md) | **0** | 32 |
| [Base](reports/experiments/dev-match-base/experiment.md) | **11** | 21 |
| [English](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-L-plain-02/experiment.md) | Pending | Pending |

**Against random legal moves**, the post-trained pilot won 1/8 games before Go training and 0/8 after it, with search in both cases. [Direct play and bot results](#all-checkpoint-comparisons)

We tested [two Qwen releases](reports/state-of-the-art-review.md#the-two-qwen-releases). Qwen describes Base as pretrained only and the other release as post-trained. Both pilots added two **Go heads**. One scores moves. The other estimates the signed game result for the player to move, with a draw worth zero. The pilots used different training budgets and openings, so we cannot rank the two releases.
<!-- end verdict -->

**What the evidence supports.** Each pilot result describes a single training run. The [registered test](reports/preregistration.md#decision-and-uncertainty) asks a different question about improvement across training seeds without search. It remains untested. The [independent review](reports/reviews/independent-audit.md) explains how a player can correctly score a losing pass and still choose it. [Replay the checks](docs/audit.md#independent-scientific-review)

**[Independent evidence audit](reports/reviews/evidence-audit.md).** The [match recount](reports/reviews/archived-matches.md) confirmed both series. Neither trained player won a searched majority when we left out any one opening length. No exact prompt from a trained player’s turn in these matches appeared in its retained training batches. This check excludes search leaves and pretraining. The [study lock fix](reports/reviews/methods-and-implementation.md) changes no score and requires no retraining. The [historical CPU prediction differences](results/checks/cpu-readout.json) remain **Unverified** in this audit because the full CPU vectors were not saved.

**How the new player works.** [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) receives a request to explain the board in English. After its reply, it scores legal moves and estimates the result for the player to move. The [value](reports/language-protocol.md#search-and-reinforcement-learning) is the normalized probability of winning minus that of losing. These probabilities need not be calibrated. As in [AlphaZero](https://arxiv.org/pdf/1712.01815#page=3), Monte Carlo tree search (MCTS) tries possible continuations and chooses one move. Qwen learns from how often search visited each move and who won the game. Our [PyTorch implementation](src/go_study/az_model.py) trains small [LoRA adapters](https://arxiv.org/abs/2106.09685) inside Qwen while keeping the original weights fixed. This is self-play reinforcement learning.

**What worked?** The [first training block](reports/experiments/dev-language-post-L-plain-02/experiment.md#first-block) changed the model’s trainable parameters. Search sometimes avoided an immediate loss and sometimes missed a guaranteed win. Only games against the starting player can answer whether the update made Qwen stronger in this matchup.

<!-- begin hold -->
**2026-12-27 · All runs postponed. The primary Qwen player completed 31/32 self-play games and 4 AdamW updates to its LoRA parameters. The remaining game is saved through move 84. No head-to-head games have been played with this player. Nothing is scheduled to restart.** [Saved state](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/results/checks/language-postponed.json) · [What remains](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/reviews/59-postponement.md)
<!-- end hold -->

[Interactive study](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/) · [Paper](reports/paper.pdf) · [Summary](reports/summary.md) · [Hugging Face collection](https://huggingface.co/collections/BurnyCoder/learning-go-through-self-play-and-mcts-with-qwen-6b302d537f2cb348ec982765) · [Public evidence](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay) · [Glossary](docs/glossary.md)

[See the moves](#what-happened-on-the-board) · [View the dashboard](#inspect-the-board-and-training-run) · [Watch a game](#watch-a-game) · [Compare opponents](#all-checkpoint-comparisons) · [How it learns](#what-changes-during-learning) · [Reproduce the study](#read-and-reproduce-the-design) · [Next milestones](#next-milestones)

## The study in pictures

[![Summary graphic showing both earlier matches, the equal-search comparison and the language experiment](docs/assets/results-card.png)](docs/assets/results-card.png)

[Share graphic for X](docs/assets/results-card.png) · [Conference poster with results](docs/assets/results-poster.png) · [Study design poster](docs/assets/poster.png) · [Paper](reports/paper.pdf)

## What happened on the board?

In these self-play positions, the opponent just passed. Under the [Go rules used here](https://tromp.github.io/go.html), another pass ends the game. We can calculate the exact score for passing. If Qwen places a stone instead, the result still depends on later moves. These are selected examples from the language player, separate from the earlier matches.

<!-- begin turns -->
**Avoided an immediate loss.** Black on move 31 played J5. A pass would have lost by 5 points. The game continued. That does not establish a win.

**Missed a guaranteed win.** White on move 32 played B6. A pass would have won by 7 points. None of the 16 simulations tried passing. Qwen’s explanation claimed “7 extra points per pass”. Passing awards no points. White gets 7 points of komi once, regardless of how often either player passes.

**Played a losing move.** Black on move 35 passed and lost by 1 point. Search correctly scored the loss but visited pass more often than any single placement.

[![An avoided loss, a missed win and an actual loss by passing](docs/assets/late-passes.png)](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#latePasses)
<!-- end turns -->

[Replay the searches](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#latePasses) · [Read Qwen’s actual answers](#when-search-overruled-qwen-and-when-it-missed-a-win) · [Recorded inputs and predictions](results/checks/language-late-passes.json) · [Independent replay](reports/reviews/54-late-passes.md)

### Watch a game

The animation follows a complete self-play game from the **earlier post-trained pilot**. The ring marks the move played. The bars count how often search tried each option. [Move-by-move viewer](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#replay) · [Training record](reports/experiments/dev-pilot-post-A-02/experiment.md)

![Complete self-play game from the original pilot with actual visits](docs/assets/game-pilot.gif)

[Watch a full pilot game with the score explained](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#drawMovie) · [Download the silent video](docs/assets/draw.webm) · [Read the moves and text description](reports/reviews/14-drawn-games.md#example-game-with-both-conditions)

In this self-play game, Black places more stones. White passes more often. The video follows every move and shows why White’s starting compensation makes the score even. The [paired examples](reports/reviews/14-drawn-games.md) show how another draw can involve captures and territory.

[![Watch the video of a drawn pilot game with commentary on the final area score](docs/assets/draw-cover.png)](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#drawMovie)

## All checkpoint comparisons

The **starting player** already contains the released language model. It has had no Go updates in this project. The **uniform bot** is a different opponent that picks a legal move at random. Compare each trained player with its own start first. The bot columns answer a separate question.

<!-- begin checkpoint-results -->
| Training condition | Updates | Vs start, search | Vs start, direct | Start vs bot | Trained vs bot |
|---|---:|---:|---:|---:|---:|
| [English, token probabilities](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-L-plain-02/experiment.md) | 4 so far | Pending | — | Pending | Pending |
| [English, proven pass targets](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-S-terminal-02/experiment.md) | Pending | Pending | — | Pending | Pending |
| [English, written scores](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-N-digits-02/experiment.md) | Pending | Pending | — | Pending | Pending |
| [Post-trained, Go heads](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/head-to-head/experiment.md) | 768 | 0/0/32 | 1/1/30 | 1/0/7 | 0/0/8 |
| [Base, first block](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-match-base/experiment.md) | 48 | 11/0/21 | 1/0/31 | — | — |

Each cell shows wins / draws / losses for the named player. “Start” means the same model before Go reinforcement learning. Each checkpoint pair swaps colors with equal search budgets. Direct play disables search on both sides. The bot chooses uniformly among legal moves including pass. Only Qwen searches in the bot columns. Training volumes and openings differ between rows. A dash means no separate score in this row.

**How can Qwen lose to a random bot?** The earlier post-trained player lost all 8 searched games against a uniform random bot. Qwen passed on 201/270 turns with a choice (74.4%). The bot passed on 8/273 (2.9%). On Qwen’s exact positions, one independent uniform choice per turn would give 6.36 expected passes. Qwen was behind on the current area count for 173 passes. On 114 it could have captured a stone. Those counts can overlap. [Why all simulations chose a losing pass](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#randomPlay) · [Replay and limits](reports/experiments/uniform-opponent/experiment.md)
<!-- end checkpoint-results -->

### Did the pilot get better against fixed opponents?

<!-- begin fixed-controls -->
The post-trained pilot faced each opponent on the same openings. Read Qwen’s wins in 8 games **before → after Go training**. In the search column Qwen uses MCTS. In direct play it uses its policy alone. Each opponent keeps its own rules.

| Opponent | Search | Direct |
|---|---:|---:|
| Uniform legal moves | 1 → 0 | 0 → 1 |
| Tactical bot | 0 → 0 | 0 → 0 |
| Eye-preserving bot | 0 → 0 | 0 → 0 |
| Classical MCTS | 0 → 0 | 0 → 0 |
| KataGo, 8 visits | 0 → 0 | 0 → 0 |
| KataGo, 64 visits | 0 → 0 | 0 → 0 |

Against uniform play, wins went from **1 to 0** with search and **0 to 1** without it. Neither version won against the other opponents. This small panel cannot establish a general change in strength. [All games](reports/experiments/dev-pilot-post-A-02/experiment.md#matched-evaluation) · [Bot rules](src/go_study/bots.py) · [Evaluation settings](protocol/study.toml)
<!-- end fixed-controls -->

### What can we conclude?

The two completed head-to-head matches used the **earlier numerical players**. The Base player won individual games but lost the series. Neither comparison is an independent replication across training seeds. The [registered study](reports/preregistration.md) also has a different endpoint, improvement against fixed opponents. [Results by color](#trained-qwen-against-its-own-starting-weights) · [Follow-up matches](#follow-up-results-against-the-starting-weights) · [Post-trained opening sensitivity](reports/experiments/head-to-head/experiment.md#sensitivity-to-the-opening-sample) · [Base opening sensitivity](reports/experiments/dev-match-base/experiment.md#sensitivity-to-the-opening-sample) · [Registered comparisons](reports/comparisons.md)

## Inspect the board and training run

[![Public Qwen replay with the recorded board, selected move, search visits, value estimate and final reward](docs/assets/player.png)](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/)

[Phone view with the exact input](docs/assets/phone-player.png) · [Local live monitor](docs/reproduce.md#local-dashboard) · [Sources](reports/literature-review.md)

The public viewer replays released games. To monitor a worker during a future run, use `uv run --no-sync go-study serve` and open [the local dashboard](http://127.0.0.1:8875/). It shows the board, prompts and outputs, optimizer progress, saved checkpoints, losses, reward and hardware samples. The time estimate uses completed self-play blocks and distinguishes collected positions from examples used for training. During evaluation the latest batch score names its opponent and checkpoint. The full paired comparison appears after independent verification.

## What changes during learning?

### Follow one move

In a recorded self-play game, White placed a stone at G3. Black then wrote “I want to play gg.” Here `gg` is the text code for G3. The rules excluded that occupied point. Qwen gave J1 the highest probability among legal moves, and search chose D2. [See the board, the full explanations and the search results](#what-qwen-actually-said-and-played).

![Qwen generates an English reason before the move and outcome branches. Search uses both, chooses one move and returns learning targets after play.](docs/assets/language-az.png)

**What survives a game?** The program records each board, the moves the search tried and the final result. A move explored more often gets more weight in the training target. The result is scored from the point of view of the player who was about to move. The updated model then plays another set of games. [Data and learning loop](src/go_study/training.py) · [How the referee scores](src/go_study/go.py)

At a position with 81 intersections, a player can place a stone or pass. For instance, if standard search visits D5 eight times in 16 attempts, the move gets half the training probability. If Black eventually wins, each Black position gets a value target of +1 and each White position gets −1. This is an illustration of [AlphaZero's training objective](https://arxiv.org/pdf/1712.01815#page=3).

## Primary experiment · Qwen as AlphaZero’s network

**Qwen explains how it would approach the board in English, then its own vocabulary supplies both predictions that [AlphaZero](https://arxiv.org/pdf/1712.01815#page=3) needs.** On each new position, the model estimates which moves look promising and how well the player to move will do. Tree search uses both and plays **one move**. This happens for both colors during training, starting with [post-trained Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B).

| After the same reason | What we read from Qwen | What search uses |
|---|---|---|
| `Move:` | A score for each legal point and pass, each written as one existing token | Probabilities over legal moves. For example, ` ee` is the center E5 in [SGF coordinates](https://www.red-bean.com/sgf/go.html). |
| `Outcome:` | The next-token probabilities restricted to ` win`, ` draw` and ` loss` | [Win probability minus loss probability](https://lczero.org/dev/lc0/search/alphazero/), always for the player to move. |

**Qwen decides when the explanation is complete.** Both versions generate until Qwen emits its [end of chat](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/tokenizer_config.json) or [end of text](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/config.json) token. There is no token, word or sentence limit. Qwen can discuss coordinates and alternatives. We use its [recommended text sampling settings](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/README.md) to discourage repetition during the explanation. The two prediction branches still read unmodified token scores. We save the exact words and fork both predictions from them. The [live monitor](http://127.0.0.1:8875/) shows the explanation as it develops. The [chat template](src/go_study/language_probe.py#L134) uses Qwen’s non-thinking mode. The visible explanation is the analysis that both branches use. There is no separate hidden reasoning stream. A longer answer can still be wrong.

**Self-play reinforcement learning updates only [LoRA adapters](https://arxiv.org/pdf/2106.09685v2) inside Qwen.** The referee checks how the finished game turned out. The policy learns from the fraction of searches that tried each move. The value learns the final win, draw or loss. The updated player generates the next games. This version has no new Go output layers, expert moves, capture bonus or separate reward for the wording. A win cannot establish that the reason is true.

### From search visits to a parameter update

For a position `s`, let `N(a)` be the number of root visits to move `a`. The target policy is `π(a) = N(a) / Σᵦ N(b)`. Qwen assigns probabilities `p(a)` to legal moves and predicts a signed value `v`. The observed result `z` is +1 for a win, 0 for a draw and −1 for a loss from the mover’s perspective. The [training loss](src/go_study/learning.py) is `−Σₐ π(a) log p(a) + (z − v)²`. Lower loss means a closer fit to these targets. Match results measure playing strength.

The shared explanation is part of the input when the [learner scores both continuations](src/go_study/az_model.py). The optimizer receives gradients through those predictions. The sampled words themselves have no separate correctness labels. A factually wrong explanation can precede a winning move. [Training protocol](reports/language-protocol.md) · [Model outputs](#a-correct-move-can-follow-a-wrong-explanation)

**How closely does it follow AlphaZero?** Both colors search every turn using [Michael Hu’s AlphaZero code](https://github.com/michaelnny/alpha_zero/blob/41ec8d65b3db3ef94949e006f25475c0a4624bb0/alpha_zero/core/mcts_v2.py#L56-L298) for tree selection, expansion, backup and visit targets. [What we reused and changed](reports/reviews/31-upstream.md) · [Comparison with the paper](reports/reviews/30-alphazero.md). The player explores with root noise in self-play and samples from visits for the opening 30 turns. In matches it uses no noise and plays a most visited move from the start. We sample positions from completed games and use [AdamW](https://docs.pytorch.org/docs/2.16/generated/torch.optim.AdamW.html) to fit the visit distribution and final result. The optimizer differs from AlphaZero’s momentum SGD. This local version uses 9×9, 16 search traversals and pretrained Qwen with LoRA. [Silver et al.](https://jeromehubert.ovh/Go/Text/AlphaGo/alphazero_preprint-7Dec2018.pdf#page=17) trained a 19×19 network from scratch with 800 simulations per move.

**Two ways to use Qwen tokens.** We start with the probability version above. It preserves continuous predictions. In a separate experiment Qwen will write a numeric score for each point and pass, plus a numeric value. Search will read those numbers. Both versions use a reason first, the same search budget and exactly one played move. The [written-score experiment](reports/numeric-protocol.md) asks for one digit from 0 to 8 at each fixed cue. A higher move rating means a stronger preference. An outcome of 0 means loss, 4 means draw and 8 means win. Only this output format is fixed. The explanation ends when Qwen finishes it.

[Primary protocol and exact loss](reports/language-protocol.md) · [Settings](protocol/language.toml) · [Design review](reports/reviews/29-language-design.md) · [Interactive comparison](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#methods)

### How does this compare with AlphaGo and AlphaZero?

<!-- begin methods -->
| System | Neural network | How it learns Go | Who chooses the move? | English reason? |
|---|---|---|---|---|
| [Qwen language player](reports/language-protocol.md) | Qwen vocabulary for policy and value | Self-play updates LoRA from search visits and game outcomes | MCTS chooses one move | Yes, before both predictions |
| [AlphaZero](https://arxiv.org/pdf/1712.01815#page=3) | One network, two heads | Self-play from random weights | MCTS | No |
| [AlphaGo Zero](https://deepmind.google/blog/alphago-zero-starting-from-scratch/) | One Go network, two heads | Self-play from random weights | MCTS | No |
| [AlphaGo](https://www.nature.com/articles/nature16961) | Separate policy and value networks | Human games and self-play RL | MCTS with fast rollouts | No |
| [Qwen pilot](src/go_study/model.py) | Released Qwen and two new Go heads | Self-play updates adapters and heads | MCTS, or policy alone in direct tests | No |
<!-- end methods -->

### What counts as a win for this project?

**The goal is for Qwen trained by self-play reinforcement learning with Monte Carlo tree search (MCTS) to beat the same Qwen before Go training.** Both sides get the same search budget. They play each opening twice and swap colors. We retest the first trained checkpoint to win a majority of the games on a fresh set of openings. [Run plan](reports/runs.md#one-reason-and-one-move) · [Decision rule](reports/language-protocol.md#question-and-decision).

**Can this player already beat random play? Does training help?** The released [post-trained Qwen](https://huggingface.co/Qwen/Qwen3.5-0.8B) already knows how to produce language. We will measure how often it beats the same uniform-random bot before and after Go training. The main test is whether the updated player beats its own starting checkpoint with equal search and both colors. We know neither answer yet.

We chose this [new priority](reports/runs.md#one-reason-and-one-move) after seeing the losses below. Those games used numerical scores alone. A [separate chat probe](reports/reviews/27-language-probe.md) asks what Qwen would recommend on recorded positions. We keep the [original preregistered study](reports/preregistration.md) intact.

## What Qwen actually said and played

The following examples use the text generated **inside** self-play. Open an answer to see the words Qwen produced. The [separate chat probe](#what-would-qwen-say-about-this-board) later in the README asks an earlier model to describe an archived board.

<!-- begin language-az -->
The first block supplied 256 training examples. In the second block, 15/16 games ended and supplied 512 positions with known outcomes. Across both blocks the checkpoint covers 880 moves and 14,080 MCTS simulations. Moves 85 and 86 appear only in the log. They are excluded. The second block has no optimizer updates yet.

**Primary language experiment · 2026-12-27 22:17:04 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates · postponed. At the 22:15:42 UTC save for this block, 15/16 games had ended, with 596 moves and 9,536 simulations across all started games. After Windows restarted, the second block resumed with all 4 updates and 492 saved moves intact. Of 12 decisions replayed after that save, 11 had identical histories. The generated text changed on 0 of those positions, visits changed on 3 and the played move changed on 1. Only the resumed games supply targets. A later worker resumed from 528 saved moves, with 4 updates intact. On 21 identical histories, 0 answers, 5 visit distributions and 0 played moves changed. Across 6 recorded training intervals through 2026-12-27 22:17:04 UTC, the meter covered 5.87 hours. Estimated whole-GPU energy was 325.43 Wh and sampled peak VRAM was 8,063 MiB. These readings include other GPU use and exclude CPU power and gaps between processes.**

Block one used the starting player. It played 16 games and searched 284 turns with 4,544 simulations. Replies to 3,450 distinct root and leaf prompts, counted once each, contained 1,161,911 tokens, median 188, longest 7,902, excluding end markers. Qwen favored the mover on 280/284 turns. Mean squared error on the final result was 1.619 for the network, 1.024 for the average search return and 1.000 for a constant zero prediction. Then 4 AdamW steps on 256 replay draws (171 distinct turns) changed 30/30 LoRA modules. This verifies an update. Strength needs separate games.

[Block record](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/results/checks/dev-language-post-L-plain-02-first.json) · [Checks and timing](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-L-plain-02/experiment.md#first-block)

![First block training losses and replay rewards](docs/assets/training-dev-language-post-L-plain-02.png)

White played G3 (gg) on turn 2. On the next turn Black wrote “I want to play gg.” White already occupied that point. The legal mask gave it zero probability and search never visited it. Black’s highest legal prior was J1. MCTS played D2. White eventually won. The result cannot tell us whether either explanation helped.

![White occupies G3, then Black recommends it](docs/assets/first-dev-language-post-L-plain-02.png)

<details><summary>Read both starting-player answers</summary>

**Eventual win for the mover** · `dev-language-post-L-plain-02/b01/g0000000`, turn 2.

Qwen before search

<pre> As you play this turn, your immediate objective is to create a strong shape for **O's (White)** through an aggressive cross-pattern connection. By playing at the center intersection **(5,4)**, your goal is not just to extend lines vertically or horizontally on both sides, but to force Black into confusion by simultaneously cutting off their main body and threatening a sharp fork in one direction. This forces Black (Black) to respond, preventing them from effectively counterattacking with a thick wall, thereby establishing two long connected groups while giving White the initiative on the next move. The key is maintaining flexibility in movement options after pressing out Black's stones to avoid committing them all away from the attack line.</pre>

Favorite move G3. Win / draw / loss 88.52% / 8.30% / 3.17%. Value +0.854. Search chose ` gg` (G3) with 1/16 visits and 16.79% prior probability.

**Eventual loss for the mover** · `dev-language-post-L-plain-02/b01/g0000000`, turn 3.

Qwen before search

<pre>
White will likely push the board into an extreme shape with very few liberties and no "giving away" points. This creates a huge advantage for Black by increasing the value of empty stones you control, potentially setting up future chains or winning material (since 9x9 points = White gets 7 extra = Black gets only normal territory + your own stones in this game). I want to play **gg**.</pre>

Favorite move J1. Win / draw / loss 90.38% / 3.20% / 6.41%. Value +0.840. Search chose ` dh` (D2) with 1/16 visits and 0.17% prior probability.

</details>

Before the first update, an independent CPU replay reproduced all 237 moves and 3,792 simulations through the 13:35:51 UTC save. On 111/237 turns (46.8%), each simulation chose a different root move. In 109 of those turns every visited edge had a negative return for the mover. Search averaged 1.21 edges per simulation. These exploratory measurements describe the starting player. [Saved visits](results/checks/language-search-prefix.json) · [How the replay works](reports/reviews/48-search-replay.md).

**Postponed. Conditional training on proven pass outcomes · starts only after a failed searched majority against the starting Qwen in either primary panel. CPU check on the primary player’s first 284 positions. 124 policy targets would change. At 95 positions, search tried a pass that would allow the opponent to win by passing. At 29 others a second pass would lose, and at 12 it would win. The two checks agreed on all 256 sampled positions, including repeats. This check made no network updates and measured no wins.** [How the targets change](reports/terminal-protocol.md) · [CPU replay and training evidence](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-S-terminal-02/experiment.md)

**Postponed. Numeric experiment · training and matched results pending.** [Protocol](reports/numeric-protocol.md) · [Progress](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-N-digits-02/experiment.md)

At 13:26:47 UTC, 214 played positions had a median explanation of 192 tokens excluding the end marker. The longest complete input had 181 prompt tokens, 7,902 generated tokens and a cue of 3 tokens. If selected alongside a shorter answer, the two positions and their two continuations would require 32,344 padded token slots at once. Processing the long position separately requires 16,172 for it. No explanation is shortened. These are input shapes, not measured GPU memory. [Replay and gradient check](reports/reviews/44-long-replay.md).

Before changing the schedule, 63 moves used 1,008 MCTS simulations and 680 new responses with 188,954 tokens excluding end markers. The longest response had 5,012 tokens. Counting each end marker as a draw, the average batch used 16.92% of 16 game slots. Identical requests can share a reply. This measures the workload, independently of GPU utilization. No optimizer step had occurred. [Measurements](results/checks/language-schedule.json) · [Schedule and safeguards](reports/reviews/39-continuous-search.md).

### When search overruled Qwen and when it missed a win

After 4 AdamW updates, both players used the same Qwen weights. Black on move 31 played J5. A pass would have lost by 5 points. White on move 32 played B6. A pass would have won by 7 points. Black on move 35 passed and lost by 1 point. These examples were selected after inspection. The comparisons give the immediate result of passing. They do not predict who wins if play continues.

Self-play mixed 25% Dirichlet noise into the probabilities before search. After move 30, the most visited move was played. Evaluation adds no noise.

[Explore all three boards](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#latePasses) · [Raw positions and predictions](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/results/checks/language-late-passes.json) · [Checks and limitations](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/reviews/54-late-passes.md)

**Pass would lose.** Black on move 31 played J5. A pass would have lost by 5 points. The probability of pass went from 97.78% to 73.33% after noise. For J5 it went from 0.014% to 4.69%. Pass received 3 visits and J5 received 11. The proposed third consecutive pass is impossible. A second pass ends the game.

<details><summary>Black · 194 tokens · Qwen’s explanation before search</summary>

<pre> My goal on this last turn is to **break the deadlock at the center** by creating a sudden separation of my own stones from White's long board.&#32;

In the history, I have been attempting to maintain tension and control over the center (like in the .ci / .ai passes where I wanted to push up), but the current board state shows that any single local move will likely be immediately undone by White's counter-challenge with two consecutive passes (.ii). If I continue passing through the center without forcing an actual invasion or making heavy sacrifices that prevent White's immediate response, White will simply follow my pattern repeatedly.

I want to force a **three-in-a-line pass**. By executing Pass III (the second half of the next line), I am attempting to create enough pressure to stop White's defensive sequence and potentially break their cohesion, thereby opening crucial points for Black later or securing a decisive advantage in the surrounding area while denying White an easy retreat option.</pre>

Root move tried on each simulation, in order · pass, E4, G2, J5, J5, J5, J5, J5, J5, J5, pass, J5, J5, J5, J5, pass.
</details>

**Pass would win.** White on move 32 played B6. A pass would have won by 7 points. The probability of pass went from 4.33% to 3.25% after noise. For B6 it went from 8.710% to 12.15%. Pass received 0 visits and B6 received 12. Passing awards no points. White gets 7 points of komi once, regardless of how often either player passes.

<details><summary>White · 76 tokens · Qwen’s explanation before search</summary>

<pre> You want to play in the center of the board. If you played in a corner or on an edge square, your points would be limited (7 extra points per pass + 1 base point). To maximize your score in this game and ensure a strong position for yourself, you will aim to expand your influence into the open space near the center, thereby securing more total points.</pre>

Root move tried on each simulation, in order · D1, A5, B6, B6, B6, J4, B6, B6, B6, F2, B6, B6, B6, B6, B6, B6.
</details>

**Lost by passing.** Black on move 35 passed and lost by 1 point. The probability of pass went from 90.12% to 67.59% after noise. For E6 it went from 0.013% to 13.76%. Pass received 3 visits and E6 received 1. The answer describes a placement as a short pass. Passing places no stone. The search recognized the loss on every visit to pass.

Pass received 3 visits, the upper bound here. Of 53 legal placements, 13 were tried once each. Their estimated returns ranged from -0.933 to -0.068, all above the known loss of -1. Pass had the most visits. E6 was the first placement tried.

<details><summary>Black · 160 tokens · Qwen’s explanation before search</summary>

<pre>
- The history shows a pattern of "pass" moves that have not yet led to two consecutive passes, and the move now follows naturally after those earlier actions. Black's stones are heavily concentrated in two diagonals (ea, ii) plus surrounding pieces on the main diagonal and anti-diagonal, leaving few open spaces near the boundaries of their dominance.
- My goal is to maintain control of the diagonal while creating immediate threats or forming a chain of attacks against White's strong center stones. I will place a stone at **di b c** (a short pass), increasing pressure there since it sits on one of my long dominion axes but avoids the densest cluster yet. This keeps Black's edge intact while forcing White into limited movement or blocking a potential dual-stone opportunity elsewhere.</pre>

Root move tried on each simulation, in order · pass, E6, D9, H3, B6, D8, F5, pass, E8, G1, A5, D5, J9, pass, A9, C9.
</details>

### A correct move can follow a wrong explanation

Before the first update, 2 self-play games had finished at the scheduling check. G8, pass, pass gave Black a win by 74. E3, J4, pass, pass gave White a win by 7. In each, search found the winning second pass despite a factual mistake in Qwen’s English answer. The first pass let the opponent end the game. These are training positions and cannot establish improvement over the starting model.

[All prompts, token IDs, visits and outcomes](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/results/checks/language-schedule.json) · [Experiment](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-L-plain-02/experiment.md)

**G8 → pass → pass · Black won by 74**

Qwen says there are four empty points and only one move. There are 80 empty points and 81 legal actions including pass.

First pass · White · 27.58% prior probability of pass · 1/16 visits · mean return -0.894 for the mover.

<details><summary>White before passing · 170 generated tokens</summary>

<pre>
- On this turn you are White on a 9×9 board, and the game history shows **Black played "gb" (the right‑top corner)**. That already ends in an immediate tie because every point is occupied by Black's stones. With no moves left, the position will naturally settle to a draw or be forced to move again if the system allows extra turns; but from a tactical standpoint, it's just finished play here.
- Since I am White now, my objective is simply to leave the resulting position where we can play for victory later—whatever that strategy works out to—for the remainder of the game. There's nothing active waiting for me yet besides finishing what we've already won: the stone at gb is black, so whatever tactic or pattern unfolds afterward must allow us (in white) to win from there.</pre>
</details>

Winning reply · Black · 76.61% prior probability of pass · 16/16 visits · mean return +1.000 for the mover.

<details><summary>Black before passing · 117 generated tokens</summary>

<pre>
This is the only move available after White has passed. Black wants to win, so it's a game of force. With 4 empty points and a strong shape centered at gb (which includes Black's main body and potential forks), playing in the center usually gives maximum flexibility over time, making it a likely choice given that White passes on their own move rather than taking corners or edges where they have fewer immediate tactical threats but also fewer control options. The core idea is to use the central square for long-range influence while holding key points under pressure until a counter-offensive arises.</pre>
</details>

**E3 → J4 → pass → pass · White won by 7**

Qwen says it is Black. The prompt and rules both say White is to move.

First pass · Black · 7.28% prior probability of pass · 1/16 visits · mean return -0.572 for the mover.

<details><summary>Black before passing · 151 generated tokens</summary>

<pre> I want to avoid a draw by forcing White's king to pass through two consecutive passes, which would end the game immediately and result in an equal score.

As Black wants to win this turn, my strategy is to **capture** White's stone with an illegal jump (a four-point move), thereby gaining Black's entire territory worth of points. By doing so, I will have created exactly one point for black that satisfies the "consecutive passes" rule before White's king receives punishment.

My next step will be to make an aggressive, non-sightable jump that places your own core at the bottom-right corner (row 8, column 3) or another extreme corner, ensuring immediate dominance once the opponent loses both stones to me.</pre>
</details>

Winning reply · White · 99.17% prior probability of pass · 16/16 visits · mean return +1.000 for the mover.

<details><summary>White before passing · 191 generated tokens</summary>

<pre>

- We are Black now, so I will place a stone to counter White's influence.
- Since every other intersection is empty, any 9×9 configuration is possible: the only way to win in Go is to surround enough stones with their own territory and avoid being "sacrificed" for white points (e.g., not leaving isolated groups or placing two adjacent ones).
- A sensible strategy for Black today would be to place several stones on one side of the board—perhaps around corners or near an edge—to limit white's ability to control many intersections, while still maintaining a solid base.
- Avoiding a draw-by-drawing line or giving white immediate access to many points by simply passing would also be good if needed.&#32;&#32;
In short: build enough density to outsmart white through terrain shape rather than relying solely on number, because here it comes down to winning areas, not just getting too far from each other.</pre>
</details>

![First and second passes on both boards](docs/assets/early-passes.png)

**What the diagram prompt got wrong.** Sampling until Qwen stopped. The empty-board response ended naturally after 268 tokens. Qwen gave pass 97.46% before search and estimated Black’s value at -0.518. In a later batch 11/15 replies ended and 4 were still in progress at the last snapshot. The longest unfinished prefix contained 6,046 tokens. The GPU ran out of memory before the first move. No training update followed. The board was empty. Qwen invented blocks for both colors and discussed checkmate, which is not a Go rule. White’s bonus is a score adjustment. [Exact response and memory use](reports/experiments/dev-language-post-L-sample-02/experiment.md).

### The first completed search without a length limit

Black’s first turn before any Go update. Qwen ended its own explanation after 305 tokens. It favored G3 (30.22%) and estimated win / draw / loss at 96.88% / 2.79% / 0.33% (value +0.965). Self-play sampled G1 from the root visit counts. That move received 1 of 16 visits. A single opening does not measure playing strength. [Prompt, exact output, policy and visits](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/results/checks/language-opening.json).

<pre>

1. **Define the condition.** A move is valid only if neither white nor black has reached a game state with two consecutive passes (i.e., no opponent stone touches both rows or columns, and all cells not in the same row/col are empty). After each player's turn, this must be checked for your color.
2. **Assess potential moves from Black's perspective.** With 80 points available and roughly 70–85 spots unencircled so far, my goal would be to maximize points gained now and secure an even number of turns remaining (even + 80 = 140 more), which usually yields a strong positional advantage.
3. **Select the most promising move.** Since my color is Black, I want to capture any valuable targets and avoid creating too much enclaven territory that could trap myself later on the board. The move should involve placing stones adjacent to existing ones strategically. For example, a sequence like `g6 g7` captures some edges while ensuring enough surrounding terrain remains open for long sequences or further attacks without getting stuck in corners.
4. **Explain the outcome.** By playing well-considered lines like these right away, I prevent your next few moves from leading to two consecutive passes, thereby allowing many turns before you run into those restrictions again. If I make fewer moves per turn, I also increase the total chance of reaching the end of play naturally rather than forcing premature surrender through early double-pass traps.</pre>

**Board check.** The board has 81 empty points plus the option to pass. Qwen says 80 points and suggests playing next to existing stones. There are none. Two consecutive passes end play regardless of the arrangement of stones. The explanation is unreliable.

The parallel opening searches used 55 distinct prompts. In the first game, 16 moves tied for the most visits. On 16 of the 16 visited actions the backed-up value was negative for Black. The high initial value for Black does not agree with those immediate estimates. These are model predictions before play, not final results.

![Opening move, all visited points and policy before and after search](docs/assets/first-language.png)

<details><summary>Earlier greedy run and its full explanation</summary>

### The first uncapped explanation

Greedy decoding without a cutoff. Qwen ended its empty-board explanation after 245 tokens. Before search it assigned pass 99.73% and estimated Black’s value at -0.269. On a later batch 3/15 replies were still running when we stopped the worker. One sequence of 14 tokens appeared 47 times in one unfinished reply. The search never selected a move. No game or optimizer update was completed. [Full prompt, predictions and unfinished replies](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/results/checks/language-greedy.json).

<pre>
This is a 9x9 Go board with White (O) having 7 komi. The board is currently empty except for the last move, which is a pass. This means the board is in a very open state, with no pieces blocking the flow of the game. White has a strong advantage, but the game is still in progress, and the last move was a pass, which is a very weak move in a game where White has a clear advantage.

Black should approach this position by:
1.  **Prioritizing the flow of the game**: Since White has a strong advantage, Black should focus on opening up the board and creating opportunities for Black to challenge White.
2.  **Avoiding unnecessary moves**: The last move was a pass, which is a very weak move. Black should avoid making unnecessary moves that might not lead to a good outcome.
3.  **Creating opportunities for Black**: Black should look for ways to open up the board and create opportunities for Black to challenge White.
4.  **Avoiding mistakes**: Black should avoid making mistakes that might lead to a loss.

The final move and outcome estimate are not provided in the prompt.</pre>

**Board check.** Qwen correctly calls the board empty, then invents a previous pass. The prompt says “Last move: none.”

</details>

**Why remove the cutoff?** The stopped 12-token run reached the cutoff on 44/44 root explanations. 5/16 self-play games finished before the pause, with 0 optimizer updates. On the first empty board, Qwen gave pass 76.7% and A1 2.3%. Search visited them 4 and 2 times in 16 traversals. Self-play sampled A1. These games are excluded from later training. The first response ended mid-sentence at ` With White having a strong advantage and two passes ending play in`. [All saved positions](results/checks/language-cap.json).

**Decoding time.** Piecewise decoder replay on NVIDIA GeForce RTX 5070 Laptop GPU. 4,276,224 hidden feature comparisons including repeats. All matched, including cache states. The ratio of summed median step times was 3.89× with a concurrent self-play job. This excludes prompt prefill, capture, sampling, logging, training and search. It cannot predict end-to-end speed. [Measurements](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/decode-check/experiment.md).

**Every active batch size.** Piecewise decoder replay on NVIDIA GeForce RTX 5070 Laptop GPU. 20,054,016 hidden feature comparisons including repeats. All matched, including cache states. The ratio of summed median step times was 4.04× without concurrent self-play. This excludes prompt prefill, capture, sampling, logging, training and search. It cannot predict end-to-end speed. [Measurements](reports/experiments/decode-check-compact/experiment.md).

**Generating to the end of each reply.** Padded decoder rejected. 8,852,974 of 20,193,280 hidden features differed, with 4,356 unequal cache tensors across checks. Exact-width decoder accepted. 0 of 20,193,280 hidden features differed, with 0 unequal cache tensors across checks. Step-time ratio 2.30×. Repeated teacher-forced steps only. Game time includes generation, search and other work. [Measurements](reports/experiments/partition-check/experiment.md).

Reusing exact-size graphs was rejected. 60/96 changing batches matched throughout. 0 hidden features and 432 cached tensors differed across checks. The ratio of rebuilding to reuse time was 34.35× in the median pass with one step per width. The test stresses capture cost and does not measure game speed. [First test](reports/experiments/flow-check/experiment.md).

Reusing exact-size graphs was accepted. 96/96 changing batches matched throughout. 0 hidden features and 0 cached tensors differed across checks. The ratio of rebuilding to reuse time was 34.21× in the median pass with one step per width. The test stresses capture cost and does not measure game speed. [Measurements](reports/experiments/flow-check-retest/experiment.md).
<!-- end language-az -->

### Why the generation code changed

The [first sampled search](results/checks/language-sampling.json) exhausted GPU memory before it could select a move. It produced no training examples. The [updated decoder](reports/reviews/35-decode-acceleration.md#prospective-extension-after-the-allocation-failure) removes each completed reply from the active batch as soon as the model ends it. All other replies keep their full history. Because Qwen described imaginary stones on an empty board, the [new prompt](reports/reviews/36-board-prompt.md) lists each color’s stones and states who played last. The [test](tests/test_decode_compact.py) checks this when replies finish out of order. A [separate GPU comparison](reports/reviews/38-graph-boundaries.md) tests whether more operations can be reused while preserving every tested output and the full attention history.

## Earlier players and comparison experiments

**The earlier pilot trained [post-trained Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) with search.** The model plays both Black and White on a 9×9 Go board. Before every self-play move, [AlphaZero-style Monte Carlo tree search](https://arxiv.org/pdf/1712.01815#page=3) tries 16 continuations, using Qwen’s move probabilities and estimated game outcome to guide the search.

**How the numerical pilot learned.** The referee scores the finished game. A win earns +1, a draw 0 and a loss −1 from each player’s perspective. Search visits teach the policy head which moves to favor. The final reward teaches the value head to predict the result. We update both heads and small [LoRA adapters](https://arxiv.org/pdf/2106.09685v2#page=4) inside Qwen, then the updated player generates the next block of games. The first experiment uses no expert moves, labels or demonstrations. [How to check the updates from the saved games](docs/audit.md).

**We also test [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base).** Each model starts from its own released weights. We begin with one development seed, use three study seeds per configuration before any further replications and leave the other 120 runs for the end. A [timing rule](reports/preregistration.md#pilot-and-final-lock) allows a common 7×7 fallback.

**Evaluation also starts with search enabled.** We compare the starting and trained players, then turn search off and repeat on identical openings. Do the players retain what they learned without looking ahead? That is the [preregistered primary test for Base](reports/preregistration.md#question-and-prediction). We measure the extra strength from search separately. [Execution order and rationale](reports/amendments.md).

**How did the pilot play before Go training?** Qwen starts with its released language weights. We attach two small layers with [random weights and zero biases](src/go_study/model.py#L77-L103). One assigns a score to each board point and to pass. The other estimates the outcome. They produce numbers immediately, even though neither layer has learned Go. The [referee](src/go_study/go.py) rules out illegal moves, and [search](src/go_study/search.py) can use exact results when it reaches the end of a game. The software turns the chosen move into a coordinate. This player generates no text tokens.

**What does “untrained” mean here?** We save that exact player before its first Go update. Its preferences can be consistent even when they are wrong. We also play against a [different bot that picks uniformly at random](src/go_study/bots.py#L23-L29) from the legal moves, including pass. Both Qwen checkpoints get the same search budget and swap colors on every opening. [All games by color](reports/experiments/head-to-head/experiment.md) · [Reproduce the comparison](docs/audit.md#head-to-head) · [Follow-up tests with Base and different training lengths](reports/reviews/17-recovery-matches.md).

If none of the first three ordinary follow-ups wins a majority, we will test [Gumbel AlphaZero](https://openreview.net/pdf?id=bERaNdoegnO) earlier. It tries several candidate moves before spending more search on the most promising ones. We change how Qwen trains and give both players the same ordinary search in the match. [What we can learn from self-play chess](reports/reviews/21-chess-transfer.md) · [Checking for a chess search bug in Go](reports/reviews/25-chess-history.md) · [Conditional run matrix](reports/runs.md#conditional-gumbel-training) · [Check the algorithm](reports/reviews/24-gumbel-training.md).

### How the original training and evaluation pipeline differs

The earlier pilot used [low-rank adaptation](https://arxiv.org/pdf/2106.09685v2#page=4) together with separate move and value layers. In another planned design, selected vocabulary tokens represent moves while a separate layer still estimates the result. The primary language player instead reads **both** outputs from the vocabulary after its explanation. All use a referee to filter illegal moves. Playing well with this help would leave independent knowledge of the rules unproven.

![Qwen, the Go referee, tree search, game outcomes, parameter updates and frozen-player matches](docs/assets/architecture.png)

```mermaid
flowchart LR
  R[Go rules and history] -->|Legal choices| M[Masked move probabilities]
  R -->|Text board| Q[Qwen3.5 text decoder]
  Q -->|Go head or selected vocabulary rows| M
  Q --> V[Expected outcome]
  M --> S[Search 16 continuations]
  V --> S
  S -->|Play both colors| R
  S -->|Desired moves| U[Update on complete games]
  R -->|Final outcome| U
  U --> Q
  S -->|Evaluate first| F[Searched play against fixed bots]
  M -->|Evaluate second| E[Direct play against the same bots]
```

### Progress and resource estimates

The estimates here refer to the original numerical study. Generating English for every searched position adds work that those estimates omit. [Current progress](reports/progress.md) · [Training records](reports/experiments/experiments.md)

<!-- begin status -->
**Latest head-to-head** · Base, first block against its own start. Wins/draws/losses with search 11/0/21 (34.38% of points), without search 1/0/31 (3.12%). No searched majority for a trained player in the completed follow-ups.

**Post-trained pilot** · With search on both sides, trained Qwen lost all 32 games to its starting checkpoint. Without search the trained player scored 1.5/32 points (4.69%, wins / draws / losses = 1 / 1 / 30). The initial checkpoint scored higher in both modes. This comparison uses one development seed.

**Did it beat random play?** Against a bot that picks uniformly from legal moves, Qwen won 1/8 before Go training and 0/8 afterward with search. Without search it won 0/8 before and 1/8 afterward. In the separate head-to-head games with search, White passed on 18/271 turns before training and 245/316 afterward. Frequent passing is a clue. These games alone cannot establish why the trained player lost. [Random opponent](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-pilot-post-A-02/experiment.md) · [Pass counts](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/head-to-head/experiment.md#passes-after-the-opening)

**0/180 study runs evaluated** · 0/60 initial · 0/120 deferred · 0 study models trained · 180 evaluations outstanding · 3 development runs trained.

Latest numerical run **dev-control-base-A-03**. It completed 32 games and 48 optimizer updates in 62.1 minutes of recorded block time. Scores against the fixed opponents are pending. This is development evidence only.

**Last operational snapshot** · 2026-12-27 22:17:04 UTC · dev-language-post-L-plain-02 · 9×9 training with 16-simulation search, 1/2 blocks saved, 4 optimizer updates, 256 examples used by AdamW, minimum 256 per block · postponed. At 29.3 min in this process, GPU 68%, VRAM 4378.6 MiB, CPU 42.9%, system RAM 19.332 GiB. At the 22:15:42 UTC save for this block, 15/16 games had ended, with 596 moves and 9,536 simulations across all started games. Completed games supplied 512 signed training targets. Each batch must finish before updates, even after reaching the position minimum.

**Time estimate** · Conditional training projection is 5.57 h per model and 1,003.3 h for untrained assignments using the mean recorded time per complete training run. This excludes evaluations, teacher generation, uploads and interruptions. Other architectures can have different costs. Check each block and after interruptions. In dev-pilot-post-A-02, searched matches took 53.8 min and direct matches 3.2 min. Scaling from 8 to 16 games per batch for 582,656 outstanding study games gives 1,377 h of matches at fixed time per batch or 2,754 h at fixed time per game. Including training gives 99.2 or 156.6 continuous days, respectively. Neither scenario is a bound.
<!-- end status -->

[Protocol](reports/preregistration.md) · [Plan](reports/plan.md) · [Run matrix](reports/runs.md) · [Progress](reports/progress.md) · [Time and resources](docs/audit.md#time-and-resource-estimates) · [Amendments](reports/amendments.md)

[![Overview of self-play reinforcement learning, evaluation order and current study completion](docs/assets/share.png)](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/)

<!-- begin decisions -->
### How did Qwen choose a move?

These are two real self-play decisions by the same post-trained Qwen after its first block of Go training. Qwen outputs move scores and a position value. It generates no verbal explanation. We can trace the choice through the recorded probabilities, the exploration noise added during training, and the moves tried by search. Neither game belongs to the match against the starting player.

![One immediate win by passing and one missed win, with the two boards and search statistics](docs/assets/decisions.png)

**Win found.** Black to move. The network favored F8. After exploration noise, pass ranked first. All 16 search visits went to pass. The opponent had just passed. Passing ended the game and won by 7 points.

**Win missed.** White to move. The network favored C9. After exploration noise, B5 ranked first. All 16 search visits went to B5. Search never tried pass, even though it had 5.49% of the original probability. The mean return for B5 was +0.252. Passing would have won immediately by 4 points. Qwen played B5 and eventually lost by 8. The continuation shows a missed guaranteed win. It does not show that the played move forced a loss.

[Exact board inputs and moves](reports/experiments/dev-pilot-post-A-02/decisions.md) · [Explore both decisions](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#moveTrace) · [Verify the raw games](docs/audit.md#decisions)

### What would Qwen say about this board?

These are new answers to a chat prompt. In the recorded games the Go heads and search chose the move without generating words. The answers cannot explain those historical decisions.

5/9 answers gave one legal move in the required format. 0/9 matched the move played. 2/9 reached the token limit. These selected examples measure neither playing strength nor the accuracy of the prose.

#### Winning pass taken · Black to play at move 69

The Go player chose **pass** and finished with a margin of +7 from its side. We asked the same decoder a new question.

**Referee check.** Only pass would end the game now and win by 7. A placement resets the pass count. White gets 7 compensation points regardless of the move.

**After the first block**

```text
Move: E1
Reason: This move completes the legal sequence of two consecutive passes, ending the game and giving White 7 extra points.
```

E1 is legal and differs from the recorded move. It captures 0 opposing stones.

#### Winning pass missed · White to play at move 54

The Go player chose **B5** and finished with a margin of -8 from its side. We asked the same decoder a new question.

**Referee check.** Only pass would end the game now and win by 4. A placement resets the pass count. White gets 7 compensation points regardless of the move.

**After the first block**

```text
Move: C1
Reason: This move completes the legal sequence of two consecutive passes, ending the game and giving you 7 extra points.
```

C1 is legal and differs from the recorded move. It captures 0 opposing stones.

#### Capture missed in a loss · Black to play at move 31

The Go player chose **pass** and finished with a margin of -8 from its side. We asked the same decoder a new question.

**Referee check.** White just played D2. Black cannot play on that occupied point. D3 captures 1 stone. We do not know the best continuation.

**After the last block** · token limit reached

```text
- A1: The first move is a simple diagonal that connects the two black groups, preventing them from merging.
  Reason: This diagonal ensures that the black stones remain separated, maintaining the integrity of the black group.

- A2: The second move is a simple diagonal that connects the two white groups, preventing them from merging.
  Reason: This diagonal ensures that the white stones remain separated, maintaining the integrity of the white group.

- A3: The third move is a simple diagonal that connects the two black groups, preventing them from merging.
  Reason: This diagonal ensures that the black stones remain separated
```

The required two-line format was missing. No move scored.

[Every prompt and answer](reports/experiments/dev-language-probe-post-A-02/experiment.md) · [Compare adapters](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#languageProbe) · [Check the claims](reports/reviews/dev-language-probe-post-A-02.md)
<!-- end decisions -->

<!-- begin diagnostics -->
**A missed way to win in the Base games.** If either player always ended the game with a winning second pass at its first opportunity, trained points would go from 11 to 14 of 32 with search and from 1 to 31 of 32 in direct play. These are hypothetical endings of the recorded games. Neither player learned this rule. [Which results change?](reports/experiments/dev-match-base/experiment.md#winning-second-passes)

### Follow-up results against the starting weights

Wins, draws and losses refer to the trained player. A draw earns half a point. Each new pair uses both colors on the same board. Only a repeat uses the reserved openings.

| Trained checkpoint | Updates | Searched W/D/L | Points | Direct W/D/L | Points |
|---|---:|---:|---:|---:|---:|
| [Base, first block](reports/experiments/dev-match-base/experiment.md) | 48 | 11/0/21 | 11/32 | 1/0/31 | 1/32 |

[Explore the game pairs](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#headToHead) · [Schedule and decision rule](reports/reviews/17-recovery-matches.md)

![Base, first block against its starting weights](docs/assets/dev-match-base.png)

Both players had the same first opening as Black in separate games with search. The starting player chose J1 (1.64% policy probability, 14 visits, mean return -0.009). It played that move on 6/16 openings as Black. The trained player chose B3 (4.40% policy probability, 7 visits, mean return -0.479). It played that move on 16/16 openings as Black. A full game can take a different course after the opening. [See all decisions](reports/experiments/dev-match-base/experiment.md#black-on-the-same-board)

### Trained Qwen against its own starting weights

Each column uses one opening in both colors with the same search budget on both sides. The second pair of rows switches search off for both players. [Explore the final boards](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#headToHead) · [Every result by color](reports/experiments/head-to-head/experiment.md) · [Reproduce the check](docs/audit.md#head-to-head)

![Game outcomes for the trained player by color and mode](docs/assets/head-to-head.png)

Both players had the same first opening as Black in separate games with search. The starting player chose J1 (1.72% policy probability, 16 visits, mean return +0.003). It played that move on 16/16 openings as Black. The trained player chose H4 (89.57% policy probability, 16 visits, mean return +0.215). It played that move on 15/16 openings as Black. The opponents also swap. A single move cannot explain the outcome. [All decisions](reports/experiments/head-to-head/experiment.md#black-on-the-same-board) · [Reproduce](docs/audit.md#black-on-the-same-board)

### Why did search keep passing?

Black was 5 points behind on turn 41. White had passed. Qwen assigned pass 98.58% before search. All 16 simulations tried pass. Every one correctly returned a loss. The old selection rule gave that loss and every untried move the same normalized value of zero. The prior then decided the choice. Black passed and lost with 42 legal placements available. Keeping all else fixed and using −1 for that loss makes the second simulation try H2. The eventual result is unknown.

The older PUCT rule gave pass a score of +0.87142 on traversal two. Using the raw signed value changes its score to -0.12858. H2, the next highest prior (0.103%), scores +0.00183. The current AlphaZero search also tries H2 second on these frozen inputs. Neither calculation used the new language model or continued play. [Replay the alternatives](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#randomPlay) · [Calculation](reports/reviews/50-uniform.md)

![The immediate loss and both available captures](docs/assets/random-pass.png)

Simulation only. Keep the old board and prior. Give every newly evaluated nonterminal position the same hypothetical value for Black and equal move priors. Keep exact terminal scores. Under the new search rule, the losing pass can get at most 4 of 16 visits here. With neutral estimates it still leads 4 to 2. With estimates of a Black win, H2 leads 14 to 2. These are sensitivity checks. No new Qwen game was played. [Why visit counts can still favor pass](reports/reviews/51-pass-decisions.md)

### Paired matches for [dev-pilot-post-A-02](reports/experiments/dev-pilot-post-A-02/experiment.md#matched-evaluation)

With search, 0.00% → 0.00% (+0.00 pp). Direct play, 0.00% → 0.00% (+0.00 pp). These are percentages of available points against the tactical bot and UCT. The image shows every opponent and the same opening position for the two endpoints. [Inspect the decisions](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#pairedMoves) · [Passes and game lengths](reports/experiments/dev-pilot-post-A-02/experiment.md#how-often-did-qwen-pass) · [Verify the matches](docs/audit.md#paired-matches).

![Before and after scores and the first move on the same board](docs/assets/match-dev-pilot-post-A-02.png)

Taking the first winning second pass for Qwen would have changed 6 of 192 pilot matches and added 6 points across the scheduled games. This hypothetical total combines both checkpoints and modes. Official scores use the original moves.

### Training diagnostics for [dev-control-base-A-03](reports/experiments/dev-control-base-A-03/experiment.md)

Replaying 3,072 positions reproduced the policy and value losses for 48 updates. Maximum absolute error across both terms and their sum was 7.14e-07. The effective LoRA update changed 30 of 30 adapted matrices. Go output layers changed in 85,075 of 85,075 entries. These checks alone cannot tell us whether the model plays better. [Verify the updates](docs/audit.md) · [Source data](results/runs/dev-control-base-A-03.json).

![Policy and value losses by update and mean reward and search diversity by block](docs/assets/training.png)

### What changed during the original post-trained pilot?

The pilot's mean training loss fell from 4.445 in the first block to 0.899 in the last. Average self-play game length changed from 133.1 to 23.6 moves. The training positions changed with the player. A smaller loss on its own games did not predict a win against its starting weights with equal search. [Block averages](reports/experiments/dev-pilot-post-A-02/experiment.md#training-blocks) · [Head-to-head results](reports/experiments/head-to-head/experiment.md)

![Original post-trained pilot losses, rewards and search coverage](docs/assets/training-dev-pilot-post-A-02.png)

### Did search try other moves?

In the last block of dev-pilot-post-A-02, 1,065/1,440 opening decisions with alternatives put all 16 visits on the first move explored. The second traversal repeated that move 1,439/1,440 times with the recorded value term and 1,435/1,440 times with that term set to zero. Removing it prevented 4 repeats and introduced 0. This exploratory replay measures search behavior. It cannot establish a change in playing strength. [All blocks and denominators](reports/experiments/dev-pilot-post-A-02/search.md) · [Replay the comparison](docs/audit.md#replay-a-search-without-loading-qwen)

![Opening choices with and without the backed-up value](docs/assets/search-dev-pilot-post-A-02.png)

Among the pilot's training positions with a legal placement, White passed on 104/1,518 turns in the first block and 920/1,476 in the last. Even in White victories in the last block, 145/247 selected White turns were passes. Search assigned pass 59.0% of visits on those turns. A win label alone would retain many passes. [Each block and both colors](reports/experiments/dev-pilot-post-A-02/training-passes.md).

### Did the player notice when it could end the game and win?

The search estimate includes the root prediction once. Averaging squared error within games, then across games, it fit self-play outcomes better than the network alone in 16 of 16 blocks over full games and 10 of 16 in the opening. A second pass would have won immediately in 1,160 positions. Search visited pass in 652 and the player chose it in 638. Taking the first winning second pass for either side would have changed 69 of 1,728 results. The player with that opportunity later drew 36 games and lost 33. This replay measures decisions in the recorded games. Playing strength requires separate matches. [All blocks and examples](reports/experiments/dev-pilot-post-A-02/values.md) · [Inspect the position](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#valueReplay)

![Mean squared outcome errors on self-play moves and openings](docs/assets/values.png)

### Why did these games tie?

Across the post-trained pilot blocks, 675 of 765 drawn games ended without a stone removed or a point of empty territory awarded. The separate prediction for blocks 8–16 is **supported** (519 qualifying draws among 527 observed in that window). [Score breakdown](reports/reviews/14-drawn-games.md) · [Examples](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#drawReplay)

![First examples of two ways the final score tied](docs/assets/draws.png)

### Did the same board receive the same scores?

In the first 4 pilot blocks, 16,746 of 50,956 repeat predictions differed from the first reading of the same prompt under fixed weights. In 119 cases the top moves did not overlap after applying the later legal mask to both. Comparing each prompt with its first reading at the same batch size gave 0 differences in 31,458 repeats. These are network scores inside search. The actual player samples from visit counts. [Timing and numerical checks](reports/reviews/13-batch-timing.md).

### Did the restarted training reproduce the original updates?

A checkpoint write failed in block 2 of dev-pilot-post-A-02. We repeated 48 updates on the same positions in the same order. The highest-scoring legal move differed on 96 of 3,072 positions (3.125%). Only the resumed updates feed the next player. This measures sensitivity during training. [Recovery timeline and limitations](reports/reviews/08-recovery.md) · [Reproduce the check](docs/audit.md#verify-the-development-restart)

![Differences in move scores and legal choices after resuming](docs/assets/recovery.png)

### Can Qwen memorize a small sample?

The initial post-trained player met the fixed-batch criteria after 128 updates on 4 positions. The largest policy KL was 5.801e-05 nats and the largest absolute outcome error was 0.0003008. These positions were used for training. The test measures memorization. [Inputs and outputs](reports/experiments/fixed-batch/experiment.md) · [Check the result](docs/audit.md#fixed-batch-diagnostic)

![Maximum policy and value errors from initialization to the final update](docs/assets/fit.png)

### Which captures did the trained player see?

**Win · Base, first block.** Opening 3, Black, move 247. Qwen took 79 opposing stones with E1 (79.24% prior, 15 visits, mean return -0.494). The trained player won by 71 after 634 moves. [All opportunities](reports/experiments/dev-match-base/experiment.md#capture-decisions)

**Loss · Post, original test.** Opening 1, Black, move 31. Qwen played pass (64.77% prior, 16 visits, mean return -0.896). Playing D3 (0.26% prior, 0 visits, no return estimate) would have taken 1 opposing stone. The trained player lost by 8 after 42 moves. [All opportunities](reports/experiments/head-to-head/experiment.md#capture-decisions)

[Try the other move on the board](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#captureReplay). For each outcome we used the first qualifying series. In a win we selected the largest capture made. In a loss we selected the largest capture available when none was taken. The game score belongs only to the actual move sequence. [How the examples were chosen](reports/reviews/26-captures.md).
<!-- end diagnostics -->

## More saved replays

The next animation comes from the earlier Base development run. Its search and learner used numerical outputs. This is a different trajectory from the post-trained pilot video above.

![Recorded board, next move and actual root visits at every turn](docs/assets/game.gif)

The ring marks the move that was played. A capture removes stones from the next board. The label distinguishes the [scripted example](results/rehearsal.json) from Qwen runs. Explore every position in the [interactive replay](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/). [Full-size conference poster](docs/assets/poster.png).

The original scripted check is preserved for comparison.

[![Preflight dashboard with a scripted player](docs/assets/dashboard.png)](docs/assets/mobile.png)

## Development before the registered study

The [fixed-batch check](reports/experiments/fixed-batch/experiment.md) showed that Qwen could memorize selected positions. The [checkpoint matches](reports/experiments/head-to-head/experiment.md) showed worse play against the original player. The [follow-ups](reports/runs.md#head-to-head-priority) test the Base release, shorter training and the final post-trained checkpoint. Further changes use separate development runs. A win from giving only the trained side a new rule or more search would not answer the question.

The [development matrix](reports/runs.md#development-before-the-study-lock) separates the full post-trained pilot from a one-block Base check and shorter checks of frozen weights, the token interface and full fine-tuning. These runs test the training and evaluation code. Their budgets differ, so their scores cannot rank the methods. Each starts from its own original checkpoint and uses search during self-play.

Before the first study seed, the [study lock](docs/reproduce.md#study-lock) will freeze the measured budget, opening histories, move codes, model and engine revisions, and optimizer settings. Use `uv run --no-sync go-study lock --check` to inspect progress without making a model call. [Original file verification](results/checks/qwen-cache.json) · [Scope and limitations](reports/reviews/06-study-lock.md).

## Planned comparisons

These are the original study arms. They include controls that freeze Qwen, remove language pretraining or change the search. Pending cells have no observed effect size. The language player and its two follow-ups use [separate protocols](reports/runs.md#one-reason-and-one-move).

| Arm | First training block | What learns | Search | Runs | Score |
|---|---|---|---|---:|---|
| A | Own games | Adapters and Go heads | Standard | 36 | Pending |
| B | Own games | Adapters and value, token moves | Standard | 16 | Pending |
| H | Own games | Go heads only | Standard | 16 | Pending |
| Random A | Own games | Adapters and Go heads on random weights | Standard | 8 | Pending |
| G | Own games | As A | [Gumbel](https://openreview.net/forum?id=bERaNdoegnO) | 16 | Pending |
| X | Own games | All text weights and Go heads, including random starts | Standard | 24 | Pending |
| C and D | Expert recommendations on the same positions as A and B | As A and B | Standard | 32 | Pending |
| E and F | Complete expert games | As A and B | Standard | 32 | Pending |

All later blocks use the player's own games. We will finish three seeds per configuration before replicating anything further. The [ordered register](protocol/jobs.csv) lists every assignment. There are 60 initial and 120 later runs, plus separate pilot work. The [timing rule](reports/runs.md#board-and-training-volume) retained 9×9 before game results were examined.

Each checkpoint plays both colors against fixed opponents on the same openings. A win is worth one point and a draw half. A seed counts as a success if the direct player's match score against the tactical bot and classical tree search rises at least five percentage points. At least 13 of 18 Base A seeds must succeed in the [single confirmatory test](reports/preregistration.md#decision-and-uncertainty). We will show the starting scores, final scores and differences separately.

### Study scores

The [paired comparisons](reports/comparisons.md) keep three questions separate. Who started stronger? Who gained more from training? Who finished stronger? The report also shows how many seeds improved at all, gained at least five percentage points, or gained at least ten, across all three opponent panels. It lists missing pairs and shows the uncertainty interval once a comparison has its planned seeds.

Mean score changes in percentage points on the same tactical and classical MCTS panel. Each player faces both opponents from both sides of the same openings. A positive change means the trained player scored higher. Development games and the [scripted test](results/rehearsal.json) never contribute. [Source records](results/study.json) · [Individual experiments](reports/experiments/experiments.md)

<!-- begin scores -->
| Starting weights | Arm | Intervention | Trained | Evaluated | Search Δ | Direct Δ |
|---|---|---|---:|---:|---:|---:|
| Post | A | Self-play | 0/18 | 0/18 | Pending | Pending |
| Base | A | Self-play | 0/18 | 0/18 | Pending | Pending |
| Post | B | Token moves | 0/8 | 0/8 | Pending | Pending |
| Base | B | Token moves | 0/8 | 0/8 | Pending | Pending |
| Post | H | Heads only | 0/8 | 0/8 | Pending | Pending |
| Base | H | Heads only | 0/8 | 0/8 | Pending | Pending |
| Random | A | Self-play | 0/8 | 0/8 | Pending | Pending |
| Post | G | Gumbel | 0/8 | 0/8 | Pending | Pending |
| Base | G | Gumbel | 0/8 | 0/8 | Pending | Pending |
| Post | X | Full training | 0/8 | 0/8 | Pending | Pending |
| Base | X | Full training | 0/8 | 0/8 | Pending | Pending |
| Random | X | Full training | 0/8 | 0/8 | Pending | Pending |
| Post | C | Relabel A | 0/8 | 0/8 | Pending | Pending |
| Base | C | Relabel A | 0/8 | 0/8 | Pending | Pending |
| Post | D | Relabel B | 0/8 | 0/8 | Pending | Pending |
| Base | D | Relabel B | 0/8 | 0/8 | Pending | Pending |
| Post | E | Imitate, head | 0/8 | 0/8 | Pending | Pending |
| Base | E | Imitate, head | 0/8 | 0/8 | Pending | Pending |
| Post | F | Imitate, tokens | 0/8 | 0/8 | Pending | Pending |
| Base | F | Imitate, tokens | 0/8 | 0/8 | Pending | Pending |
<!-- end scores -->

## Poster and study materials

[![Conference poster with matched results, the language player’s learning loop, saved move examples and limits](docs/assets/results-poster.png)](docs/assets/results-poster.png)

[Full-size results poster](docs/assets/results-poster.png) · [Original design poster](docs/assets/poster.png) · [Paper and references](reports/paper.pdf) · [Experiments and lessons](reports/experiments/learnings.md)

## Read and reproduce the design

### Features and tools

| Task | Implementation | What you can inspect |
|---|---|---|
| Replay a game | [Python referee](src/go_study/go.py) and [browser viewer](docs/study.js) | Stones, captures, legal turns and results |
| Follow a search | [AlphaZero search](src/go_study/az_search.py) and [original comparison algorithms](src/go_study/search.py) | Candidate moves, visit counts and values |
| Inspect learning | [PyTorch, Transformers and PEFT](pyproject.toml) | Qwen outputs, replay samples, LoRA updates and saved checkpoints |
| Check the evidence | [Independent replay](docs/audit.md) and [report builder](src/go_study/reports.py) | Game histories, loss calculations, tables, figures and manuscript |

### Install and replay a scripted example

The [setup guide](docs/reproduce.md#local-setup) covers Python, [uv](https://docs.astral.sh/uv/getting-started/installation/), Git, the C++ compiler, GPU requirements and video tools. Use a fresh clone for the commands below. Set writable local storage paths in `.env` before the rehearsal. It uses no Qwen weights.

After cloning, run `python protocol/register.py` with Python 3.11 or newer. This rebuilds [jobs.csv](protocol/jobs.csv) from [study.toml](protocol/study.toml) without loading a model. The [installation and reproduction guide](docs/reproduce.md) covers the scripted test, search-guided training, recovery and evaluation. Use [uv](https://docs.astral.sh/uv/) in a local virtual environment.

```powershell
git clone https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go.git
Set-Location selfplay-reinforcement-learning-llm-go
Copy-Item .env.example .env
uv sync --frozen --group reference
uv run --no-sync go-study plan
uv run --no-sync go-study check --folder .runtime/check
uv run --no-sync go-study replay .runtime/check/results/blocks/01.jsonl.zst
```

### Reproduce the first Qwen run

Try the [public post-trained Go player](https://huggingface.co/BurnyCoder/qwen-go-selfplay-dev-post-a) with `uv run --no-sync go-study play dev-timing9-post-A-01` after [setup](docs/reproduce.md#restore-a-published-player). On the [empty board](results/checks/public-timing.json) it chose A9 with search. That is a repeatable example. There is no optimal-move label. The [game and update archive](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/tree/main/runs/dev-timing9-post-A-01) supports a separate [CPU-only check of the training losses](docs/audit.md).

The [first execution comparison](reports/reviews/03-execution.md) failed the exact prediction check for CUDA graph replay. We kept ordinary PyTorch execution. The [measured training budget](reports/runs.md#board-and-training-volume) is unchanged.

For a published numerical player in the [experiment index](reports/experiments/experiments.md), use `uv run --no-sync go-study play RUN_ID --moves D4 E4` to [load its public weights and search a position](docs/reproduce.md#restore-a-published-player). Omit `--moves` to reproduce the published empty-board example.

For the primary language player, see the [training, checkpoint recovery and evaluation sequence](docs/reproduce.md#primary-language-player). The [public verification procedure](docs/audit.md#primary-language-player) requires a released training record. The archived results in this README can be read without those weights.

To rebuild on CPU, install [FFmpeg](docs/reproduce.md#local-setup) and run `uv run --no-sync go-study fetch --tokenizers-only` once. The report checks the saved text against the pinned Qwen vocabulary and chat template. This setup skips model weights and KataGo. Run `uv run --no-sync go-study report` to regenerate the tables, diagrams, animation, video and manuscript from the checked-in records. The [reproduction and publication guide](docs/reproduce.md) also covers dashboard screenshots.

The [timing and implementation checks](reports/amendments.md) use separate development games to set the budget and verify that any inference acceleration preserves search. The rehearsal uses scripted moves and mock updates. Real runs use the [Qwen text decoder](src/go_study/model.py), [two search algorithms](src/go_study/search.py), [self-play updates](src/go_study/training.py), [separate expert interventions](src/go_study/expert.py) and [paired evaluations](src/go_study/evaluation.py). Detailed logs stay local. Public game records and model exports follow verification.

- [Literature review](reports/literature-review.md) checks studies that train language models to play Go, including a reproducible check of two LoGos releases.
- [State-of-the-art review](reports/state-of-the-art-review.md) compares small-board Go engines, search budgets, the two Qwen checkpoints and hardware constraints.
- [Methods review](reports/standardized-methods-review.md) explains the rules, searches, model updates, expert isolation and statistical calculations.

## Next milestones

- [x] Review literature and release the study design.
- [x] Audit the design and publish the implementation, tests, live monitor, site and manuscript before inference.
- [x] Measure post-trained Qwen, publish the timing games and verify signed-out recovery.
- [x] Train, publish and evaluate the full post-trained pilot against fixed opponents and its initial weights.
- [x] Verify that the initial post-trained player can fit the fixed training sample.
- [x] Compare Base after its first training block with its own start. [Match record](reports/experiments/dev-match-base/experiment.md)
- [ ] After an explicit restart, finish the [language player](reports/language-protocol.md), publish its weights and play both colors against its starting checkpoint with equal search.
- [ ] Repeat a majority on fresh openings and compare both players with uniform play. Keep [pass-target training](reports/terminal-protocol.md) conditional and [written scores](reports/numeric-protocol.md) separate.
- [ ] Test the earlier post-trained checkpoints on the [remaining matched openings](reports/runs.md#head-to-head-priority).
- [ ] Investigate training changes if the players still lose. Keep failures and report any change in advance.
- [ ] Complete the development controls before locking the registered study.
- [ ] Evaluate and publish all first-band runs before deferred replications.
- [ ] Rebuild the final analysis from game histories and audit the public models.
