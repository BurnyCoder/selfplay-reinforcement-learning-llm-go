# Standardized methods for testing whether Qwen learns Go

**26 December 2026 · Design recommendations before preregistration**

The primary measurement is the change in match score when a player chooses its own moves without search, before and after self-play. Search generates the lessons during training. Turning it off at evaluation tests whether those lessons changed the player's decisions. A separate set of games turns it back on. See the [literature review](literature-review.md) for what previous experiments measured and the [state-of-the-art review](state-of-the-art-review.md) for comparable small-board workloads.

The publications below motivate the methods. Specific budgets, thresholds, opponent mixtures and test cases are proposals for this project. None of the checks below represents a passed implementation test.

## Agree on a game before comparing players

Use the [Tromp–Taylor rules](https://tromp.github.io/go.html) on 9×9, with 7×7 as a timing fallback for the whole experiment. Black plays first. Add 7 points to White on 9×9 or 9 on 7×7. These komi choices follow [KataGo's opening books](https://katagobooks.org/). They need not equalize the scores of weak players. Switch colors for every opening.

1. Start history with the empty board. Place on an empty point. Remove opposing groups without liberties first, then friendly groups without liberties. A liberty is an orthogonally adjacent empty point.
2. Reject a placement if its resulting stones match any earlier board on this path, independent of turn. This is positional superko. A lone stone vanishing without changing the board is illegal. Several connected stones can disappear legally if they leave a new arrangement. Pass is always legal at a live state.
3. End after two consecutive passes. Count each stone and every connected empty region touching that color alone. Count a region touching both colors or neither for neither side. Leave surviving stones on the board. With Black area $B$, White area $W$ and komi $k$, Black's outcome is $\mathrm{sign}(B-W-k)$. Reverse it for White. A draw has value zero and earns half a match point.
4. Disable resignation. A time limit or watchdog interruption leaves an unfinished game to recover and inspect. Keep separate state for branches of the search tree. A reusable search entry needs matching rules, history, pass state, player and checkpoint. A neural prediction for the same text can still require different legal masks.

### Where reference implementations differ

| Resource | What to reuse | Difference to handle |
|---|---|---|
| [GoBench rules](https://github.com/RolandGao/gobench/blob/ed7d369ef524bf946943670ad542c125e32c5c8e/gobench/go_rules.py#L24-L106) | Cross-check placements with full history. | The caller supplies the color and manages turns, game end and scoring. Isolate mutable state between branches. |
| [sgfmill board API](https://mjw.woodcraft.me.uk/sgfmill/doc/1.1.1/boards.html) | Cross-check captures and final area. | The caller enforces ko and adds komi. |
| [OpenSpiel Go](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/games/go/go.cc#L227-L250) | Study search and opponent code separately. | A detected superko can end in a draw. A game length cap also ends play. Our referee removes repetitions from the legal set. |
| [Pgx Go](https://github.com/sotetsuk/pgx/blob/87278d2d6e677fd87248c457207b59cfa42e578d/pgx/_src/games/go.py#L90-L120) | Reuse the [batched self-play pattern](https://proceedings.neurips.cc/paper_files/paper/2023/file/8f153093758af93861a74a1305dfdc18-Paper-Datasets_and_Benchmarks.pdf#page=28). | Repetition can end the game as a loss. The strict Black-win check awards White a tie under integer komi. |
| [KataGo preset](https://github.com/lightvector/KataGo/blob/7c2d949c89872bcb040e8ee1189cd3193ee4a3bb/cpp/game/rules.cpp#L362-L370) | Set positional superko, area scoring, multi-stone suicide, no tax, no button and explicit komi. | The preset sets 7.5. Its [area calculation](https://github.com/lightvector/KataGo/blob/7c2d949c89872bcb040e8ee1189cd3193ee4a3bb/cpp/game/boardhistory.cpp#L621-L635) uses extra life and territory logic. Replay and score all games independently. |

**Minimum counterexamples.** Two passes on an empty board give White exactly the komi margin. Surround the corner pair A1–B1 with White on A2, B2 and C1. With Black on A1, Black playing B1 removes both black stones. It is legal if the resulting three-white-stone board is new and illegal if it occurred earlier. Starting from empty, compare the move sequences `pass A2 A1 B2 pass C1` and `pass A2 pass B2 pass C1 A1 pass`. In each sequence Black moves first. B1 is legal only after the first history. Also test a capture that saves the placed stone, immediate ko recapture, a longer repetition, a neutral region, an integer-komi tie and two sibling branches with different forbidden boards. Apply all eight rotations and reflections to the histories, masks and actions together. Pass must map to itself.

## What the two searches teach Qwen

Monte Carlo tree search (MCTS) tries continuations before choosing a move. Its **policy target** is the distribution the network should learn from that search. The move actually played is one sample or recommendation. Keeping these two records separate matters most when the search can examine only a fraction of the legal moves.

| Decision | AlphaZero-style search, primary | Full Gumbel AlphaZero, matched comparison |
|---|---|---|
| Explore the root during self-play | Mix random Dirichlet probabilities into the network prior. | Draw one Gumbel perturbation per legal move and reuse it across the search. |
| Allocate simulations | Balance estimated value, prior probability and visits at each node using PUCT. | Thin the root candidates by sequential halving. At deeper nodes track an improved policy. |
| Choose the self-play move in this proposal | Sample in proportion to root visits. | Take the best final score among the most visited actions. |
| Teach the move distribution | Normalize root visits. Unvisited moves receive zero mass. | Adjust network logits by completed action values. Unvisited legal moves can retain mass. |
| Teach the value | Final game result from the side to move. | Same. |

These are proposed implementations for the study. [Silver et al., pp. 3–4 and 12–15](https://arxiv.org/pdf/1712.01815#page=3) describe the AlphaZero loop, including the distinction between self-play and evaluation. [Danihelka et al., §§3–5, 7 and appendices A–F](https://openreview.net/pdf?id=bERaNdoegnO#page=3) distinguish the full Gumbel variant by its interior selection rule. Their [ICLR paper, also available in this conference archive](https://huggingface.co/datasets/Chelsea707/Conference_2020-2025/blob/main/ICLR/2022/Policy%20improvement%20by%20planning%20with%20Gumbel.pdf), links to [DeepMind Mctx](https://github.com/google-deepmind/mctx/tree/6c8e6b744fd87d4b1f478cee37284da5ff17c698). We use that revision as the numerical reference for the search components. Go rules provide exact transitions. No learned dynamics model is needed despite the name of the Mctx function.

### Shared state, values and budget

At a nonterminal position $s$, let $L$ be the legal moves including pass, $\ell_a$ the network logits, $p=\mathrm{softmax}_L(\ell)$ the legal prior and $v(s)\in[-1,1]$ the estimated outcome for the player to move. Maintain the full rules history at each node. Recompute legality after every move and restrict selection, exploration, normalization and policy loss to legal actions. A terminal state ends the simulation before any policy call. An empty legal mask on a live state is an error. Mctx's [root mask and interior selection](https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/action_selection.py#L132-L215) require the Go wrapper to handle interior legality explicitly.

Let $N_a$ count traversals of edge $a$, $n=\sum_{a\in L}N_a$, and $Q_a$ be the mean backed-up return to the player choosing $a$. A nonterminal edge negates the child value. A terminal edge contributes the exact result for the mover. Equivalently, in [Mctx's backup](https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/search.py#L247-L293), use reward and discount $(0,-1)$ or $(z_{\rm mover},0)$, respectively. Store the terminal winner separately so the value label for each training position can be reconstructed. For frozen policy targets $\pi$, the data loss is

$$
\mathcal L=(z-v)^2-\sum_{a\in L}\pi_a\log p_a.
$$

This follows [AlphaZero, Eq. 1](https://arxiv.org/pdf/1712.01815#page=3) with regularization specified separately. For fixed targets, cross-entropy and the Gumbel paper's forward KL in Eq. 12 give the same model gradient. Their values differ by target entropy, so report entropy and KL separately when comparing sparse and dense targets.

**Budget proposal.** Start each move with a fresh root evaluation and complete $D=16$ simulations. Require $\sum_a N_a=16$. [Mctx initializes the root separately](https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/search.py#L325-L387), so its root node count reaches 17. Training labels use the edge counts. At most 17 positions need network evaluation per move, fewer on terminal paths. Batch across independent games and finish each simulation's backup before starting the next in that tree. Report model positions, forward batches, terminal hits, elapsed time, memory and legal moves visited. Equal simulations alone cannot establish equal runtime.

**Evidence for a small budget.** [AlphaZero's Go configuration](https://arxiv.org/pdf/1712.01815#page=14) used 800 training simulations. [Danihelka et al., Figs. 2–4](https://openreview.net/pdf?id=bERaNdoegnO#page=7) include 16 training simulations on 9×9 Go for **MuZero** variants, with 800 evaluation simulations and two seeds in Fig. 2. Their AlphaZero comparison in Fig. 4b used chess. Neither establishes that 16 simulations suffice for Qwen. Even with no revisits, a 16-simulation search covers at most 16 of 82 actions on an empty 9×9 board or 16 of 50 on 7×7.

### Primary search and first visits

Use the following proposed PUCT score, where $P$ is the prior used during search and $t=1+n$ includes the node's initial evaluation. Let $u$ be the node's current mean value including its initial prediction. Let $l,h$ be the minimum and maximum of $u$ together with the visited actions' $Q_a$ values.

$$
\underset{a\in L}{\arg\max}\left[
q_a^*+\left(1.25+\log\frac{t+19652+1}{19652}\right)
P_a\frac{\sqrt t}{1+N_a}\right],
\qquad
q_a^*=\begin{cases}(Q_a-l)/\max(h-l,10^{-8})&N_a>0\\0&N_a=0.\end{cases}
$$

This follows [Mctx's exploration coefficient](https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/action_selection.py#L48-L92) and [default value transformation](https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/policies.py#L37-L47). Using these conventions with exact Go transitions is a specific AlphaZero-style implementation choice. The parent and siblings can also have nearly identical estimates, in which case rescaling can amplify small differences. Track distinct root actions, maximum visit share, value range and target entropy by game phase. Freeze the choice before the study.

**A short-search trap.** Compare [Mctx's two value transformations](https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/qtransforms.py#L24-L85) on an empty board with uniform priors, no noise and every prediction and backed-up return exactly zero. With fixed bounds $[-1,1]$, a visited move scores 0.5 before exploration and an unseen move scores zero. For $t\le16$, the largest unseen exploration bonus is bounded by $1.251\sqrt{16}/82<0.062$ on 9×9 and $1.251\sqrt{16}/50<0.101$ on 7×7. The first chosen move therefore receives all 16 visits. With the proposed relative transformation, every value term is zero and each of the 16 visits reaches a different move. This is an analytical fixture. Real model estimates and root noise change the calculation.

During self-play only, propose $P=0.75p+0.25\eta$ at the root, with symmetric Dirichlet noise $\eta$ of concentration $10/|L|$ per legal action. This holds total concentration fixed as the board fills. The constant 10 is a study heuristic, inspired by [AlphaZero's inverse scaling](https://arxiv.org/pdf/1712.01815#page=14). Use [OpenSpiel's legal-action mixing order](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/python/algorithms/mcts.py#L329-L343). [Mctx's wrapper](https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/policies.py#L80-L122) adds noise before its root mask, which can change the effective mixture. Use $P=p$ elsewhere. Save $\pi_a=N_a/D$ and sample the move from it.

### Gumbel comparison and unvisited moves

Use [Mctx's full variant](https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/policies.py#L125-L231). Draw independent standard Gumbels $g_a$ once. Select the top $m=\min(8,|L|)$ legal actions by $\ell_a+g_a$, without replacement. Give every candidate a visit and concentrate subsequent visits on stronger candidates. Reuse $g$ to rank eligible actions by $\ell_a+g_a+\sigma_a$. Use the highest score among actions tied for most visits as the recommendation. Omit Dirichlet noise. The cap of eight preserves revisits at this budget. The paper usually takes $\min(D,16)$ on Go, which would exhaust 16 simulations in the first round with at least 16 legal moves.

For visited actions $V=\{a:N_a>0\}$, use the [mixed estimate from Appendix D, Eq. 33](https://openreview.net/pdf?id=bERaNdoegnO#page=17). At $n=0$, use the raw network estimate $v$. Otherwise compute

$$
v_{\rm mix}=\frac{v+n\,\frac{\sum_{a\in V}p_aQ_a}{\sum_{b\in V}p_b}}{1+n},
\qquad
C_a=\begin{cases}Q_a&a\in V\\v_{\rm mix}&a\notin V.\end{cases}
$$

Use prior weights within the visited set. The visit count governs how much to trust their weighted mean. Following [Mctx's completion and scaling code](https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/qtransforms.py#L88-L194), guard against underflow and set the scale as follows. The initial review proposed float32. The [implemented search](../src/go_study/search.py) uses float64 for legal logits, probabilities and action values in NumPy and the float32 minimum positive normal for the prior floor. The [reference test](../tests/test_search.py) compares results within tolerance. The search uses

$$
\sigma_a=(50+\max_b N_b)c_{\rm scale}
\frac{C_a-\min_b C_b}{\max(\max_b C_b-\min_b C_b,10^{-8})},
\qquad
\pi'=\mathrm{softmax}_L(\ell+\sigma).
$$

Propose $c_{\rm scale}=1$ to follow [Appendix F's board-game setting](https://openreview.net/pdf?id=bERaNdoegnO#page=18). Override Mctx's default 0.1 explicitly. The larger multiplier can make small estimated value differences decisive after rescaling. Compute extrema over legal entries and test against Mctx with compact legal arrays, since padding invalid slots with the mixed value can affect extrema when all legal moves have been visited.

At interior nodes choose the legal maximum of $\pi'_a-N_a/(1+n)$, following [Eq. 14 and Mctx](https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/action_selection.py#L163-L239). Save the final root $\pi'$ as the policy target, excluding $g$. Follow the Mctx recommendation for self-play throughout. Appendix F also describes exploring by visits early in games. Record this implementation choice. The improvement arguments in Appendices B–C rely on accurate values. A learned evaluator and finite search can violate those assumptions.

### Proposed checks before a Qwen run

These are test expectations derived from the algorithms. No model or search benchmark has run.

| Scripted fixture | Required observation |
|---|---|
| Empty 9×9 board, eight candidates, 16 simulations, distinct perturbed logits | [Mctx's schedule](https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/seq_halving.py#L23-L88) permits prior visit counts 0 eight times, 1 four times, 2 twice, 3 twice. The sorted positive counts are 4, 4, 2, 2, 1, 1, 1, 1. |
| Equal legal logits, zero values and returns, fixed distinct Gumbels | The completed target is uniform across all legal moves even though only eight receive visits. A visit target would fail this check. |
| Three legal moves, then only pass legal | Use the [legal-count-specific schedule](https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/action_selection.py#L142-L160). Expect sorted counts 7, 7, 2 and then 16. Test the final pass as a terminal edge with no network call. |
| Large illegal logit at a root and a descendant, including a forbidden repetition | Zero illegal visits, zero illegal target mass, finite loss and legal mass summing to one. Verify each stored history by replay. |
| Forced two-ply line ending in a win for the second mover | The final edge backs up +1 and the preceding edge −1. A nonterminal child prediction of +0.75 backs up −0.75. |

Compare CPU fixtures with the pinned Mctx components using the same scripted logits, values and noise arrays. Require identical non-tied selections and counts and report the maximum probability error. Separate explicit tie tests from this comparison because Mctx adds tiny random PUCT perturbations. Freeze a seeded tie ordering shared by both arms for evaluation.

For the matched study, evaluate both trained networks directly by their best legal logit and with the **same noise-free PUCT** choosing the most visited move. For each checkpoint, subtract the direct score from its own searched score to estimate the immediate effect of search. Separately compare the two training procedures with a common evaluation mode. A native Gumbel search at evaluation would also change the decision procedure and would need a separate game budget. Interpret the training comparison as a joint change to exploration, allocation, acting and policy targets. The design cannot attribute a gain to any one component alone.

## Qwen as a policy and value model

Use the [two pinned releases](state-of-the-art-review.md#the-two-qwen-releases) separately. Serialize the same board, turn, komi, pass state and fixed recent history for both. Supply no teacher, answer, future move or result. Preserve complete history in the referee. If two histories produce the same text but different legal moves, the network's value estimate cannot distinguish them. Record the aliasing and the information supplied through masking.

Read the last non-padding hidden vector $h$ from the [text decoder](https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L1730-L1796). Apply a new scalar value head with a hyperbolic tangent for the bounded outcome. Train it in every condition. Compare unpadded and padded batches, disabling automatic special tokens and chat templates. Assert identical token IDs across checkpoints for the actual inputs.

| Move output | First block uses own search | First block relabels own games | First block imitates expert games |
|---|---|---|---|
| New linear head mapping $h$ to every point and pass | A, primary | C | E |
| Existing tied vocabulary rows applied to $h$ | B | D | F |

For the language interface, choose one existing token ID per move including pass, with a unique, reversible map fixed before evaluating games. Test that appending each code to the exact prompt preserves the prefix and adds precisely that token. A literal coordinate might split into multiple tokens. Gather the corresponding vocabulary rows for scoring and compare logits and gradients against gathering from the full output. The [Transformers forward pass](https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L1789-L1796) slices sequence positions before projection. Setting `logits_to_keep=1` alone still scores the vocabulary. Test the final real token in right-padded batches.

Both interfaces normalize over legal actions and use one model evaluation per position. A–B compares the whole readout, including initialization, trainability, the mapping and prior token frequencies. Initial strength with random Go heads is specific to those heads. Report the frozen initial player, final player and difference for each run. These experiments do not estimate ordinary free-form chat performance.

### Which parameters learn

[Hu et al., Eq. 3](https://arxiv.org/pdf/2106.09685v2#page=4) freeze a matrix $W$ and train a low-rank increment, giving $Wx+(\alpha/r)BAx$. The number of adapter parameters for a linear map is $r(d_\mathrm{in}+d_\mathrm{out})$. The paper's [Table 5](https://arxiv.org/pdf/2106.09685v2#page=10) compares projection choices in GPT-3 on language tasks. It supplies a reason to compare them and no optimal rank for Go.

Propose ordinary LoRA with $r=8$, $\alpha=16$, zero dropout and fixed bfloat16 text weights for A–F. Configure [PEFT target modules and saved heads](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L692-L730) explicitly. Record the initializer. [PEFT's default](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L373-L386) uses Kaiming-uniform $A$ and zero $B$. Hu et al. describe Gaussian $A$. Both start with zero increment.

- In six [full-attention layers](https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L830-L870), target `q_proj` and `v_proj`. Here the query projection also produces a gate.
- In 18 [linear-attention layers](https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L556-L641), target `in_proj_qkv`. A single adapter on this fused matrix shares an input subspace and can change keys as well as queries and values. [Microsoft's implementation guide](https://github.com/microsoft/LoRA/blob/c4593f060e6a368d7bb5af5273b8e42810cdef90/README.md#L120-L132) illustrates the distinction between adapting a matrix and selected slices.
- From the [text dimensions](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/blob/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68/config.json), expect $6\times2+18=30$ target modules and $8[6(1024+4096+1024+512)+18(1024+6144)]=1{,}351{,}680$ adapter weights, excluding heads. Verify names and shapes against the actual loaded decoder. Exclude vision, auxiliary prediction modules and tied embeddings from adaptation. Compare initial outputs with adapters disabled, then verify changed adapters, unchanged frozen weights and identical predictions after save and reload.

Train only the new Go heads on each frozen released model as controls. Repeat A with LoRA on a frozen random backbone. For a separate full-training comparison update the entire text model and Go heads from Base, post-trained and random starts. Random controls share architecture and encoding. Reuse each random run once for both contrasts and preserve that dependence in analysis. In particular, a frozen random network with adapters answers a different question from full training from scratch.

## Training signals and expert isolation

Adopt 16 equal blocks of updates. This is a fixed-budget comparison, distinct from [KataGo's replay and randomized search allocation](https://arxiv.org/pdf/1902.10565#page=4). Keep the player fixed during game collection for a block. Finish every sampled game, shuffle all eligible positions with a recorded seed, select the fixed count without replacement and consume each selected position once. Count discarded surplus, all generated moves and actual model calls. Sampling positions gives longer games proportionally more weight. Report game lengths.

| Condition | First block policy label | First block outcome | What stays paired |
|---|---|---|---|
| A and B | Own root visit shares | Own game | Initial weights and exact saved first-block histories for C or D |
| C and D | Normalized teacher root edge counts | Same outcome from A or B | Same sampled moves, order, update count and initialization as A or B |
| E and F | One-hot indicator of the move the teacher actually played | Outcome of that expert game | Same complete teacher games and selected positions for both interfaces and both checkpoints within seed |

Restart every condition independently. At the end of block one clear the training pool in every arm. Use 15 blocks of the current player's own self-play thereafter. A relabeled position retains the outcome of the behavior that produced it. The label therefore need not estimate the return of following the teacher's recommendation. Measure C–A and D–B separately from E–A and F–B after block one and at the end. Comparing imitation to relabeling changes the state distribution, move labels and origin of value targets together.

**Expert protocol.** Pin the teacher engine, network, threads, search settings and selection rule. Propose a 64-visit cap. Use a distinct evaluation network. They still share the KataGo family. Send the exact [ordered move history, rules, player, board size and komi](https://github.com/lightvector/KataGo/blob/7c2d949c89872bcb040e8ee1189cd3193ee4a3bb/docs/Analysis_Engine.md#L70-L85). Set `ignorePreRootHistory=false` and disable root symmetry pruning. Reject substituted rules even if a later response contains a move. Keep all raw responses with their query and turn IDs.

Use only the final [analysis response](https://github.com/lightvector/KataGo/blob/7c2d949c89872bcb040e8ee1189cd3193ee4a3bb/docs/Analysis_Engine.md#L230-L286). Check distinct legal moves, pass encoding, positive total support, finite nonnegative `edgeVisits` and absence of copied `isSymmetryOf` rows. Map omitted legal moves to zero. Normalize by the reported sum and log it separately from root visits. Preserve alternatives and the move actually played. These are distillation labels. The pre-search `policy`, child `visits` and [KataGo's native training target](https://github.com/lightvector/KataGo/blob/7c2d949c89872bcb040e8ee1189cd3193ee4a3bb/cpp/program/play.cpp#L917-L947) have different meanings.

**Leakage controls.** Use separate input manifests for pure games, expert games, teacher responses, development and test. Record the parent checkpoint and source for each example. Reject a teacher record, expert checkpoint or evaluation game entering a pure run, including later seeds. Compare canonical histories, board positions and exact prefixes under all eight board symmetries. Shared opening patterns arise naturally. Report overlap by depth and a sensitivity analysis excluding affected openings without replacing them. Prior exposure during pretraining remains unknown. See the [documented split failure](literature-review.md#training-qwen-to-finish-small-board-games) and [Lones on data leakage](https://arxiv.org/pdf/2108.02497#page=8).

## Match design and statistical analysis

### Fixed opponents and test openings

Before observing study scores, generate 64 distinct histories from rules-only sampling, 16 each at four, six, eight and ten non-pass opening moves. Keep development and test families disjoint after symmetry grouping. Replay each opening twice against each opponent setting, once per player color. Use the same opening, opponent seed and tie conventions before and after training. Cache a match only when weights, rules, full opening, search mode, precision and randomness are identical. A reused game adds no independent evidence.

| Panel | Opponents added | Games per checkpoint and play mode |
|---|---|---:|
| Primary | Tactical bot and classical MCTS | $64\times2\times2=256$ |
| Four opponents | Uniform legal play including pass and a random bot avoiding its own eyes | $64\times2\times4=512$ |
| Five opponents | One distinct KataGo evaluator at 8 and 64 visits | $64\times2\times6=768$ |

These totals are nested. Average the two KataGo scores first, giving that opponent one fifth of the largest panel. Report each setting and color as well as the aggregate. Check for floor and ceiling effects on development games before freezing the panel. Keep the primary panel unchanged if one bot proves easy in the main study.

- The proposed tactic maximizes stones captured immediately, breaks ties with a recorded seed and otherwise uses [eye-avoiding random play](https://github.com/maxpumperla/deep_learning_and_the_game_of_go/blob/master/code/dlgo/agent/naive.py). An eye is an enclosed space that can help a group live. Freeze the exact corner and edge heuristic. This is a simple control inspired by [Pachi's playout tactics](https://github.com/pasky/pachi/blob/master/playout/moggy.c).
- For classical MCTS, use [UCT](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/python/algorithms/mcts.py#L126-L143), which explores untried moves before revisits, and simulated random legal continuations to terminal scores. Use 128 completed traversals per decision, independent of the neural budget. Count initial root expansion separately. A budget of 16 could not revisit even one of 82 legal moves at an empty root. Lock the exploration constant, rollout policy, tie rule, move selection and pass handling before starting.
- Evaluate the same checkpoints by direct legal argmax and with the common 16-simulation PUCT search. Keep the after-block-one assessment to direct play on the primary panel for A–F. No test result selects a later checkpoint, board, opponent, search rule or budget.

### What counts as improvement

For seed $i$, checkpoint $c$ and opponent $j$, let $S_{icj}$ be the mean of win = 1, draw = ½ and loss = 0 over the 128 paired games. With search off, calculate the gain in percentage points on the two primary opponents as

$$
\Delta_i=100\left(\frac{S_{i,\mathrm{final},1}+S_{i,\mathrm{final},2}}{2}
-\frac{S_{i,\mathrm{start},1}+S_{i,\mathrm{start},2}}{2}\right).
$$

A gain of at least five percentage points counts as a success. For each panel also report the fractions with a strictly positive gain and with a gain of at least ten points. The thresholds overlap. For example, 100 match points before and 113 after give $100(113-100)/256=5.078125$ points. A gain of 12½ match points gives 4.8828125 and misses. Classify from the unrounded scores.

**Primary test.** Let $p$ be the probability that a fresh independent training seed clears the five-point threshold for Base A on these fixed matches. Test $H_0:p\le0.5$ against $H_1:p>0.5$ once, at 5%, after all 18 Base A seeds. If $k$ clear the threshold, the boundary tail probability is

$$
P(X\ge k\mid p=0.5)=2^{-18}\sum_{j=k}^{18}\binom{18}{j}.
$$

With 12 successes this is 0.11894. With 13 it is 0.04813. Even three successes out of three give 0.125. The early results are descriptive. Under the planning assumption $p=0.8$, the probability of at least 13 successes is 0.86708. These are design calculations, with no observed wins.

Use a separate two-sided exact 95% interval for $p$. At 13 of 18 it is approximately [0.4652, 0.9031]. It includes 0.5 because the two-sided procedure assigns less probability to each tail. Keep the direction fixed in advance. A count below 13 leaves the primary hypothesis unconfirmed. An upper confidence limit below 0.5 weighs against it. Even a positive verdict concerns repeatable gains on this panel. It does not imply a positive mean gain, dominance over each bot or a particular human rank.

<details>
<summary>Check the planning arithmetic with SciPy</summary>

The [binomial test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html) returns an interval using the alternative chosen for that call. The [survival function](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binom.html) uses a strict upper tail.

```python
from scipy.stats import binom, binomtest

for k, n in [(12, 18), (13, 18), (3, 3)]:
    print(k, n, binomtest(k, n, 0.5, alternative="greater").pvalue)
print(binomtest(13, 18, alternative="two-sided").proportion_ci(method="exact"))
print(binom.sf(12, 18, 0.8))
```

</details>

### Replication, failure and uncertainty

The 20 configurations comprise six LoRA conditions per checkpoint, two frozen-backbone heads-only controls, two Gumbel repeats of A, three full-training starts and one random frozen model with LoRA. Use 18 seeds for each standard A and eight for each of the other 18 configurations. This gives $2\times18+18\times8=180$ runs. Use independent random streams for initialization, sampling, search and evaluation, matching the relevant streams across configurations. Keep development seeds separate.

| Order | What must finish | Count |
|---|---|---:|
| First three seeds | Post-trained A first and Base A second, then the rest of the 36 pure runs, then 12 relabeling and 12 imitation runs. Finish evaluation, release and review for all configurations before a fourth seed. | 60 |
| Deferred replication | For seeds 4–8, finish the 60 pure runs before the 20 relabeling and 20 imitation runs. | 100 |
| Last | Seeds 9–18 for standard A from each released checkpoint. | 20 |

The endpoint schedule is $180\times2$ checkpoints $\times2$ play modes $\times768$ games. The first-block checks add $(2\times18+10\times8)\times256$. Together these imply **582,656 scheduled games before reuse**. This figure counts evaluation work. The primary independent sample size is still 18. Opponents, positions, color swaps, seeds shared across contrasts and repeated checkpoints do not supply independent training replications.

Report the post-trained A count and interval separately. For Base versus post-trained, calculate the mean paired differences in start, final score and gain across 18 pairs. Use eight matched seeds for controls and secondary contrasts. Show each difference. For descriptive uncertainty, [resample whole pairs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) with the same indices on both sides. Preregister the interval method, resample count and random seed. Small-sample bootstrap coverage can be poor. [Colas et al.](https://arxiv.org/pdf/1904.06979#page=7) study several unpaired reinforcement learning comparisons. Their results warn about small samples and do not validate this specific paired procedure. Treat secondary contrasts as exploratory.

Keep poor outcomes in the analysis. Resume interrupted jobs with the original seed. Document irrecoverable technical failures, show both extreme success counts for missing seeds and withhold the primary verdict if any Base A run remains incomplete. Any change motivated by study scores requires a dated amendment and separate reporting. Do not select only promising configurations for late replication.

## Research and reproducibility checks

1. **Separate exploration and testing.** Use [Nanda's research process](https://www.lesswrong.com/posts/hjMy4ZxS5ogA9cTYK/how-i-think-about-my-research-process-explore-understand) to investigate specific failures on development seeds. A timing pilot can set a common position budget. The proposed board rule compares 16 times the slowest of three timed groups of 16 complete games with updates against eight hours. If 9×9 misses, repeat on 7×7. If both miss, retain 7×7 and revise the forecast before looking at scores. A feasibility pilot supplies no evidence for the primary test.
2. **Freeze the procedure.** Publish the seed order, opponents, openings, budgets, configuration, target definitions and failure rules before study outcomes. Distinguish generated games, selected positions, optimizer updates and evaluation games. [Henderson et al.](https://arxiv.org/pdf/1709.06560#page=4) and [Patterson et al.](https://www.jmlr.org/papers/v25/23-0183.html) motivate recording implementation choices and sources of variation.
3. **Prove recovery.** Following [PyTorch's checkpoint guidance](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), preserve model, new heads, optimizer and update state. Include sampler and random states, game histories, pending training examples, log offsets and completed match IDs. Interrupt a scripted run at each stage. Compare resumed moves, target counts, updates and reports against an uninterrupted trace. Record known nondeterminism on the selected backend.
4. **Report competing explanations.** Preserve failed seeds and examples where better loss, teacher agreement or stronger searched play coincides with worse direct play. Distinguish measured differences from proposed mechanisms, following [Lipton and Steinhardt](https://arxiv.org/pdf/1807.03341#page=2). Report uncertainty units, hardware, software revisions, all exclusions and costs using the [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist).

## Diagnostic added after observing excessive passes

For the [post-trained pilot](experiments/dev-pilot-post-A-02/experiment.md), measure the search target on the examples sampled for training. In the [AlphaZero objective](https://arxiv.org/pdf/1712.01815#page=3), the policy cross-entropy uses a search distribution while the value is fit to a terminal result. Restricting attention to eventual winners does not tell us which moves contributed to winning. Our [measurement](../src/go_study/training_passes.py) sums pass visits and divides by all visits at selected roots, excluding forced choices. We show actual pass frequencies separately. A [historical Go example](https://github.com/leela-zero/leela-zero/issues/152) and [a check of terminal replies](reviews/10-development-values.md) explain why suppressing all passes could harm play. Any change to training requires a separate match against the original starting weights under the same inference rules.

## Transfer and evaluation controls

Use the [same inference procedure](reviews/21-chess-transfer.md#decision-before-seeing-a-new-score) on both sides of any checkpoint comparison, even if training used Gumbel AlphaZero. A change to both training and match search would obscure what the fitted weights contribute. The [chess evaluation](https://arxiv.org/pdf/2609.37447v1#page=21) also groups the two colors when resampling. Our [opening analysis](reviews/20-opening-sensitivity.md) additionally stratifies by opening length and pairs the two modes. This remains a description of a fixed training run.

The [chess history check](reviews/25-chess-history.md) tests both a rule and its use by search. When advancing a [Tromp–Taylor game](https://tromp.github.io/go.html) keep all earlier colorings even at interior nodes. Exact rule enforcement takes priority over a move's predicted likelihood. Our [test](../tests/test_search_history.py) gives both branches the same visible input. The [archive replay](../src/go_study/history_audit.py) separately asks which roots would have had an extra action without the earlier boards. These checks cover different failure modes. Neither requires additional model inference.

Do not copy the auxiliary ranking formula in [Chess-R1 appendix C.2](https://arxiv.org/pdf/2507.00726v3#page=13) without checking its sign. The paper defines the best rank as one, yet the printed fraction increases toward the worst rank. The [released scoring helper](https://github.com/krafton-ai/Chess-R1/blob/830c059702e7b2d51ddd923a8c9a577c3f6d06d5/verl/utils/reward_score/lichess.py#L143-L162) logs a decreasing rank statistic. It returns the actual move value, which the [reward calculation](https://github.com/krafton-ai/Chess-R1/blob/830c059702e7b2d51ddd923a8c9a577c3f6d06d5/verl/utils/reward_score/lichess.py#L283-L312) can use. This does not resolve which implementation the authors used in the ablation. We use neither rank formula.

## Updating a language policy with a checkable reward

In [PPO equation 7](https://arxiv.org/pdf/1707.06347v2#page=3), form a probability ratio by exponentiating the difference between current and recorded action log probabilities. Multiply the ratio and its clipped counterpart separately by the advantage. Take their minimum, then negate to minimize a loss. The [OpenAI implementation](https://spinningup.openai.com/en/latest/_modules/spinup/algos/pytorch/ppo/ppo.html) uses this order. Clipping the ratio alone would give the wrong gradient for actions moving in the harmful direction. Clipping also gives no hard bound on the divergence of the full policies. Specify the distribution used to sample each token, including masks, temperature and any search term. Exclude formatting tokens inserted by the program.

[Fu et al. Appendix D](https://arxiv.org/pdf/2612.06546v1#page=10) similarly mask out tokens generated by a different actor. Their use of a group of completions and an expert answer differs from learning one sampled action per turn with a value baseline. In a game the final outcome can be checked exactly, yet the best action and many claims in natural language cannot. Use [rule-based transitions](https://tromp.github.io/go.html) to score concrete predictions such as a capture. Report the accuracy of a constant predictor on the very same turns. As [Parfenova](https://arxiv.org/pdf/2609.22245v1#page=7) illustrates, a fluent description, a changed choice and a strong move are different observations.

## Primary language experiment

Use [Michael Hu’s AlphaZero search](https://github.com/michaelnny/alpha_zero/blob/41ec8d65b3db3ef94949e006f25475c0a4624bb0/alpha_zero/core/mcts_v2.py#L56-L298) with the published visit-dependent exploration coefficient. [OpenSpiel](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/python/algorithms/mcts.py#L137-L144) implements the corresponding raw PUCT score for a given coefficient. See the [source review](reviews/31-upstream.md) for what was reused and adapted. Keep the earlier Mctx transform in its original arms. The [tied decoder](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py) scores ordinary text tokens after one generated prefix. Selecting rows before the softmax is equivalent in real arithmetic to conditioning the full next-token distribution on that finite set. Illegal moves get zero mass. Win minus loss is the expectation of the signed reward, as in [Leela](https://lczero.org/dev/lc0/search/alphazero/). Train with [AlphaZero Eq. 1](https://arxiv.org/pdf/1712.01815#page=3) for the data terms, using [PyTorch AdamW](https://docs.pytorch.org/docs/2.16/generated/torch.optim.AdamW.html) on LoRA parameters. The [implementation](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/adamw.py#L18-L54) enables decoupled decay. At learning rate α and weight decay λ the shrinkage factor is 1 − αλ before the bias-corrected adaptive step. A separate [scalar test](../tests/test_az_reference.py) checks zero and nonzero gradients, both moments and shrinkage. Use the [published visit-dependent exploration coefficient, sampling schedule and position replay](reviews/30-alphazero.md) for the primary player. The earlier PPO and concrete claim discussion concerns alternatives. Only the [terminal game result and visits](language-protocol.md) supply primary training labels.

**Historical greedy run, superseded before the current experiment.** The [amended protocol](language-protocol.md) replaced greedy decoding with [sampling from the top scoring tokens](../src/go_study/az_sampling.py). The earlier procedure follows for reference. Use [Qwen’s own template](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/chat_template.jinja) and [end marker](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/config.json), with an explicit request for public board reasoning. In the [model card](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/README.md), the authors flag a looping risk in the optional separate thinking mode of this small checkpoint. Keep the existing public-answer mode and deterministic greedy choice to reuse identical requests within an actor. It need not terminate promptly or follow instructions. Use [left padding](https://huggingface.co/docs/transformers/en/llm_tutorial#wrong-padding-side) with the mask, cumulative positions and a [Qwen cache](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L1302-L1369). [Scripted tests](../tests/test_eos.py) check independent stopping and full-prefix replay. This changes neither the [search target](language-protocol.md) nor the evaluation criterion.

**Sampling natural responses.** The released [Qwen3.5-0.8B card](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/README.md) supplies different settings for text and vision. We use the public text settings. The [vLLM implementation](https://docs.vllm.ai/en/v0.34.0/api/vllm/model_executor/layers/utils/#vllm.model_executor.layers.utils.apply_penalties) applies the presence penalty to a mask of the generated output. It does not penalize the board prompt. We preserve that distinction. [Stable descending sort](https://docs.pytorch.org/docs/2.16/generated/torch.sort.html) breaks equal scores by vocabulary index. Draw from the restricted categorical distribution with [NumPy PCG64](https://numpy.org/doc/stable/reference/random/bit_generators/pcg64.html) using the same prompt and seed for each checkpoint. Changing decoding can alter the prior as well as termination. A comparison with interrupted play cannot measure the causal effect on strength.

## Variable-length generation and input checks

Use the [Qwen chat template](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/chat_template.jinja) and check the actual tokenizer before transferring the [chess paper’s newline recommendation](https://lucasdino.github.io/assets/files/llm_chess_neurips_forlm_2025.pdf#page=14). The [executable comparison](../tests/test_go_explanation.py) finds no such merge in its three tested diagram endings. This removes one concrete explanation for the observed misreading. The [new prompt](../src/go_study/az_tokens.py) uses a lossless occupied-point list in [SGF coordinates](https://www.red-bean.com/sgf/go.html) and explicit turn facts.

Use the [Transformers cache reorder methods](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/cache_utils.py#L2112-L2115) to continue exactly the pending rows after a stop. See the [runtime design](reviews/35-decode-acceleration.md) for what the paired comparison does and does not test. [Local recovery](../src/go_study/decode_recovery.py) identifies actual adapters using the bytes of a [safetensors serialization](https://huggingface.co/docs/safetensors/api/torch#safetensors.torch.save). Recovery excludes all incomplete prose and redoes both readouts.

## Locating graph boundaries

[NVIDIA documents](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/features/torch_compile_and_piecewise_cuda_graph.md#L176) how splitting around ordinary attention can avoid capturing variable work. We test this principle for one-token decode, with [Qwen's layer math](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L847-L992) and the [pinned SDPA call](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/integrations/sdpa_attention.py). The [comparison](reviews/38-graph-boundaries.md) separately checks fixed and shrinking batches. No claim about end-to-end Go speed is inferred from upstream measurements.

## Serving distinct prompts in one search batch

[PyTorch graph memory sharing](https://docs.pytorch.org/docs/2.16/notes/cuda.html#sharing-memory-across-captures) requires correct execution order and nonconcurrent replay. Retain one capture per actual active width, with a cloned step output, and reset the backing state on changes of row ownership. [Orca §4.2](https://www.usenix.org/system/files/osdi22-yu.pdf#page=9) reserves up to a known maximum response length. Here response length is unknown, so a memory pressure check only defers admission. Individual answers run to a model terminator or an explicit failure. [Protocol for numerical, timing and independent search tests](reviews/39-continuous-search.md).

## Checking discrete score tokens

Apply the [digit-only softmax and numerical expectation](https://github.com/ai4sd/number-token-loss/blob/c71cc9bb4286cf635163b461a5a4040ab0cd4a22/ntloss/core.py#L366-L377) to a known one-token alphabet. Keep the actual token IDs and their digit scores for independent reconstruction. [PyTorch's hard sample](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/functional.py#L2286-L2299) illustrates detaching the soft quantity while retaining its gradient. Here the hard choice is deterministic argmax over allowed digits, with no Gumbel perturbation. Calculate the zero-valued correction before addition so that floating point subtraction cannot perturb the chosen integer. The [estimator is biased](https://arxiv.org/pdf/1308.3432v1#page=7). Check the backward result against the explicit derivative of the surrogate, separately from the forward parser. Finite differences on a step function would test a different derivative.

In [ChessBench Table A4](https://arxiv.org/pdf/2402.04494v2#page=19), distinguishing the number of games from the number of targets changes the interpretation of a comparison. Count actual moves, outcomes, optimizer examples, decoder calls and emitted tokens separately. Check equality of initial adapters and budgets, record each player's actual game lengths and compute, and compare each player to its own start. [The numeric experiment](numeric-protocol.md) uses a separate opening family. Variation in openings, histories and the sampled games prevents a clean causal estimate of an interface effect.

## Freezing the two players

[PyTorch CUDA graphs](https://docs.pytorch.org/docs/2.16/notes/cuda.html#graph-memory-management) reuse addresses established at capture. Resolve checkpoint identity first, freeze each player, compare [all parameter names including aliases](https://docs.pytorch.org/docs/2.16/generated/torch.nn.Module.html#torch.nn.Module.named_parameters), dtypes, devices, shapes, strides and identical frozen bytes, then bind those parameters before the first capture. Keep all adapter storage disjoint even when the initial and final values happen to agree. Check alternating calls and deliberately malformed pairs with the [storage tests](../tests/test_az_storage.py). Report parameter bytes separately from observed device memory. See the [evaluation review](reviews/45-evaluation-storage.md).

## Training on visited actions with verified endings

[CrazyAra](https://github.com/QueensGambit/CrazyAra/blob/500da21e0bd9152657adbbc6118f3ebbc660e449/engine/src/node.cpp#L923-L947) forms a policy from wins when a node is won and can remove losses from visits before normalizing. Our [conditional experiment](terminal-protocol.md) limits the proof to passes. For visits $N_a$ and a permitted set $A$, the target is $N_a\mathbf{1}[a\in A]/\sum_{b\in A}N_b$ when the denominator is positive. Use only a visited winning terminal pass if one exists. Exclude a pass proven losing when other visited actions remain, and otherwise preserve ordinary targets. Omit a missed terminal win and any zero-denominator position from the training draw. The actual legal mask still includes pass. The signed value label is unchanged.

[End-game-first training](https://arxiv.org/pdf/1903.12328v2#page=6) motivates a temporary focus on endings. Our eligibility criterion uses the rule context of an actual searched decision, not its distance in plies from the eventual end. Include the other eligible positions later. The same [held-out comparison](language-protocol.md#training-and-evaluation-commitments) and a different opening family are essential because success with a stronger inference solver would not answer the learning question.
