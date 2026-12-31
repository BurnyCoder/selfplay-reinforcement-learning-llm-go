"""Build the dated research manuscript from versioned records and the same visual evidence as the site.

Text uses ReportLab paragraphs to preserve selectable links and wrapping.
https://docs.reportlab.com/reportlab/userguide/ch6_paragraphs/
"""
import re
from datetime import date
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

from .go import coordinate
from .registry import DESIGN
from .reports import COLLECTION, GIT, HUB, SITE, findings, fmt, forecast, scores
from .visuals import GREEN, INK, MUTED, fonts

BASE = GIT+"/blob/main/"
REFS = [
    ("Silver et al. Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm.",
     "https://arxiv.org/pdf/1712.01815"),
    ("Guo et al. Can Large Language Models Play Games? A Case Study of A Self-Play Approach.",
     "https://arxiv.org/pdf/2403.05632#page=13"),
    ("Ma et al. Mixing Expert Knowledge: Bring Human Thoughts Back To the Game of Go.",
     "https://proceedings.neurips.cc/paper_files/paper/2025/file/87e4f12ba93d03011deb2a9d15535045-Paper-Conference.pdf"),
    ("KataGo-LLM-Team. Experiment 06, a public 9×9 Qwen engineering record.",
     "https://github.com/BrightonLiu-zZ/KataGo-LLM-Team/blob/81649b8ba26a88cfdbea7afb3ad771734e7eaf93/docs/EXP06-EVIDENCE.md"),
    ("Danihelka et al. Policy improvement by planning with Gumbel. ICLR 2022.",
     "https://openreview.net/forum?id=bERaNdoegnO"),
    ("Qwen. Released checkpoints, text configurations, revisions and license comparison.",
     BASE+"reports/state-of-the-art-review.md#the-two-qwen-releases"),
    ("Hu et al. LoRA. Low-rank adaptation of large language models.","https://arxiv.org/pdf/2106.09685v2"),
    ("Tromp and Taylor. Logical rules of Go.","https://tromp.github.io/go.html"),
    ("DeepMind. Mctx reference selection, transforms and sequential halving.",
     "https://github.com/google-deepmind/mctx/tree/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src"),
    ("Wu. Accelerating self-play learning in Go. KataGo.","https://arxiv.org/pdf/1902.10565"),
    ("KataGo. Analysis engine, input histories, final responses and edge counts.",
     "https://github.com/lightvector/KataGo/blob/v1.19.0/docs/Analysis_Engine.md"),
    ("OpenSpiel. Reference UCT edge score and traversal.",
     "https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/python/algorithms/mcts.py"),
    ("Henderson et al. Deep reinforcement learning that matters.","https://arxiv.org/pdf/1709.06560"),
    ("SciPy. Exact binomial test and confidence intervals.",
     "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html"),
    ("Lones. How to avoid machine learning pitfalls. Leakage and evaluation.","https://arxiv.org/pdf/2108.02497"),
    ("Original preregistration, including the design and exclusions.",
     GIT+"/blob/preregistration-v1/reports/preregistration.md"),
    ("Study settings, ordered runs and timing rule.",BASE+"protocol/study.toml"),
    ("Run order amendment before model inference.",BASE+"reports/amendments.md"),
    ("Scripted preflight evidence and test inventory.",BASE+"results/rehearsal.json"),
    ("Frozen study records, scores and paired estimates.",BASE+"results/study.json"),
    ("Derivations, optimizer choices, interval definitions and source comparisons.",
     BASE+"reports/standardized-methods-review.md"),
    ("Reproduction instructions, logs, setup and recovery.",BASE+"docs/reproduce.md"),
    ("Research collection and checkpoints.",COLLECTION),
    ("Public data release and compressed histories.",HUB),
    ("Study explorer and replay.",SITE),
    ("Update audit. Loss reconstruction, parameter changes and search replay.",BASE+"docs/audit.md"),
    ("Exploratory search intervention, assumptions and equations.",BASE+"reports/reviews/05-search-diagnostics.md"),
    ("Development restart, discarded work and paired replay analysis.",BASE+"reports/reviews/08-recovery.md"),
    ("Fixed-batch criteria, sampling rule and interpretation.",BASE+"reports/reviews/07-fixed-batch.md"),
    ("Outcome predictions and terminal pass counterfactuals.",BASE+"reports/reviews/10-development-values.md"),
    ("Repeated prompts, legal move sets and timing under recorded search.",BASE+"reports/reviews/13-batch-timing.md"),
    ("PyTorch. Numerical accuracy of batched operations.",
     "https://docs.pytorch.org/docs/2.16/notes/numerical_accuracy.html#batched-computations-or-slice-computations"),
    ("Tied scores. Time split, prediction, game histories and exact counts.",BASE+"reports/reviews/14-drawn-games.md"),
    ("Primary experiment. Token projections, search, training, hypotheses and comparison.",BASE+"reports/language-protocol.md"),
    ("Leela Chess Zero. Win, draw and loss conversion.","https://lczero.org/dev/lc0/search/alphazero/"),
    ("Silver et al. Mastering the game of Go with deep neural networks and tree search.","https://www.nature.com/articles/nature16961"),
    ("DeepMind. AlphaGo Zero, starting from scratch.","https://deepmind.google/blog/alphago-zero-starting-from-scratch/"),
    ("Loshchilov and Hutter. Decoupled Weight Decay Regularization.","https://arxiv.org/pdf/1711.05101v3"),
    ("Hu. AlphaZero for Go. Source, license and modifications.",BASE+"reports/reviews/31-upstream.md"),
    ("Natural decoding. Predictions, repeated output and interruption.",BASE+"results/checks/language-greedy.json"),
    ("Qwen. Sampling settings for text generation.","https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/README.md"),
    ("Sampled decoding. Full answer, remaining replies and memory failure.",BASE+"results/checks/language-sampling.json"),
    ("Board representation, operational checks and recovery.",BASE+"reports/reviews/36-board-prompt.md"),
    ("First searched move. Exact prompts, vocabulary predictions and visits.",BASE+"results/checks/language-opening.json"),
    ("Decoder partitions and changing batches.",BASE+"reports/experiments/partition-check/experiment.md"),
    ("Turn history and scheduling checks.",BASE+"reports/reviews/39-continuous-search.md"),
    ("Terminal self-play decisions, exact prompts and English responses.",BASE+"results/checks/language-schedule.json"),
    ("Prospective protocol for written move scores and outcome digits.",BASE+"reports/numeric-protocol.md"),
    ("Zausinger et al. Regress, Don’t Guess. Number token expectation, Algorithm A1.",
     "https://arxiv.org/pdf/2411.02083v3#page=14"),
    ("Bengio et al. Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation.",
     "https://arxiv.org/pdf/1308.3432v1#page=7"),
    ("Ruoss et al. Amortized Planning with Large-Scale Transformers: A Case Study on Chess.",
     "https://arxiv.org/pdf/2402.04494v2"),
    ("Implementation and checks of the written score experiment.",BASE+"reports/reviews/43-numeric-implementation.md"),
    ("Second-pass positions. Search replay, exact responses and scoring.",BASE+"reports/reviews/54-late-passes.md"),
    ("Conditional training protocol. Verified endings and curriculum.",BASE+"reports/terminal-protocol.md"),
    ("Comparing repeated searches after a language training interruption.",BASE+"reports/reviews/56-language-resume.md"),
    ("Terminal replay design checks and independent policy reconstruction.",BASE+"reports/reviews/57-terminal-implementation.md"),
    ("Retained self-play games, uncommitted turns and final worker telemetry.",BASE+"results/checks/language-postponed.json"),
    ("Postponement, recovery boundary and interpretation of the comparison.",BASE+"reports/reviews/59-postponement.md"),
    ("First language block. Search, outcomes, optimizer steps and adapter changes.",
     BASE+"results/checks/dev-language-post-L-plain-02-first.json"),
    ("Independent review. Hypotheses, scope and reproducible checks.",BASE+"reports/reviews/independent-audit.md"),
    ("Independent game replay. Decisions, pass outcomes and archive digests.",BASE+"results/checks/independent-go.json"),
    ("CPU check of the four saved language predictions.",BASE+"reports/reviews/independent-readout.md"),
    ("Opening pairs, uncertainty and study decision rule.",BASE+"reports/reviews/independent-statistics.md"),
    ("Zausinger et al. Numerical expectation and alternative losses, equations 1–6.",
     "https://arxiv.org/pdf/2411.02083v3#page=3"),
    ("Development match recount, sensitivity to opening length and input overlap.",
     BASE+"reports/reviews/archived-matches.md"),
    ("Go rules, implementation, optimizer and study lock.",BASE+"reports/reviews/methods-and-implementation.md"),
    ("Checkpoint boundaries and language replay.",BASE+"reports/reviews/language-evidence.md"),
    ("Evidence and verification limits.",BASE+"reports/reviews/evidence-audit.md"),
]


class Paper:
    """Fixed-width pages. Reject overflow before a manuscript is released."""

    def __init__(self,path,day):
        fonts()
        self.c = Canvas(str(path),pagesize=A4,invariant=True)
        self.width,self.height = A4
        self.left = 65
        self.w = self.width-2*self.left
        self.c.setTitle("Can Qwen learn Go by playing itself?")
        self.c.setAuthor('Libor “Burny” Burian')
        self.day = day
        self.num = 0

    def text(self,x,y,text,size=10,font="Body",color=INK,center=False):
        self.c.setFont(font,size)
        self.c.setFillColor(HexColor(color))
        fn = self.c.drawCentredString if center else self.c.drawString
        fn(x,self.height-y,text)

    def rule(self,y,color=GREEN,pt=.7):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(pt)
        self.c.line(self.left,self.height-y,self.left+self.w,self.height-y)

    def check(self):
        if self.y>self.height-56:
            raise ValueError(f"Manuscript page {self.num} extends to {self.y:.1f} pt")

    def page(self,section):
        if self.num:
            self.check()
            self.c.showPage()
        self.num += 1
        title = "HYPERCURIOUS LAB     /     "+section.upper()
        # Reserve a gap before the date even in the longer appendix headings.
        size = min(8,(431-self.left)/stringWidth(title,"Bold",1))
        self.text(self.left,35,title,size,"Bold",GREEN)
        self.text(441,35,self.day,8,"Body",MUTED)
        self.rule(46)
        self.rule(self.height-43,"#bccdc5")
        self.text(self.left,self.height-26,"Self-play reinforcement learning for small-board Go",8,"Body",MUTED)
        self.text(self.width-self.left-10,self.height-26,str(self.num),8,"Bold",GREEN)
        self.y = 63

    def head(self,title,pt=14):
        self.y += pt+4
        self.text(self.left,self.y,title,pt,"Bold")
        self.y += 10

    def p(self,text,pt=10.1,pad=0,color=INK,gap=8,*,literal=False):
        def link(match):
            index = int(match[1])
            return f'<link href="{escape(REFS[index-1][1])}" color="{GREEN}">[{index}]</link>'
        body = (escape(text).replace("\n","<br/>") if literal else
                re.sub(r"\[(\d+)\]",link,escape(text.replace("**","").replace("→","to"))))
        style = ParagraphStyle("main",fontName="Body",fontSize=pt,leading=pt*1.38,textColor=HexColor(color))
        part = Paragraph(body,style)
        _, height = part.wrap(self.w-2*pad,self.height)
        self.y += height
        part.drawOn(self.c,self.left+pad,self.height-self.y)
        self.y += gap

    def formula(self,text):
        self.y += 15
        self.text(self.width/2,self.y,text,10.6,"Bold",GREEN,True)
        self.y += 14

    def table(self,fields,rows,widths,height=18,pt=8.5):
        """Left-align labels. Columns have units in their headers and never clip text."""
        for n,row in enumerate([fields,*rows]):
            self.c.setFillColor(HexColor(INK if not n else ("#eaf2ed" if n%2 else "#fafbf9")))
            self.c.rect(self.left,self.height-self.y-height,self.w,height,fill=1,stroke=0)
            x = self.left+5
            for value,portion in zip(row,widths,strict=True):
                value = str(value)
                face = "Bold" if not n else "Body"
                available = self.w*portion-9
                size = min(pt,pt*available/max(1,stringWidth(value,face,pt)))
                if size<6.9:
                    raise ValueError(f"Too little room for {value}")
                self.text(x,self.y+height*.68,value,size,face,INK if n else "#ffffff")
                x += self.w*portion
            self.y += height
        self.y += 8

    def figure(self,file,ratio):
        h = self.w*ratio
        # ReportLab names the PDF object by image data for ImageReader, by path for strings.
        # https://docs.reportlab.com/reportlab/userguide/ch2_graphics/
        self.c.drawImage(ImageReader(str(file)),self.left,self.height-self.y-h,self.w,h)
        self.y += h+6

    def finish(self):
        self.check()
        self.c.save()


def manuscript(data,path,assets):
    """Regenerate the narrative from committed measurements. Separate estimates from observations."""
    # Date this edition independently of the last training activity and the older readout check.
    stamp = max(data.get("as_of",data["at"])[:10], "2026-12-31")
    day = date.fromisoformat(stamp).strftime("%d %B %Y")
    p = Paper(path,day)
    c = data["counts"]
    trials = data["simulations"]
    train = DESIGN["training"]
    ev = DESIGN["evaluation"]
    s = DESIGN["search"]
    n = len(DESIGN["seeds"])
    games = ev["per_length"]*len(ev["lengths"])*4
    p.page("Research protocol and evidence")
    p.rule(74,INK,2)
    p.text(p.width/2,112,"Can Qwen learn Go by playing itself?",21,"Bold",INK,True)
    p.text(p.width/2,139,"Search-guided reinforcement learning with a language model",12,"Body",GREEN,True)
    p.rule(155,INK,1)
    p.text(p.width/2,183,'Libor “Burny” Burian',11,"Bold",INK,True)
    p.text(p.width/2,201,"Hypercurious Lab    /    burian.lib@gmail.com",9.7,"Body",INK,True)
    p.y = 217
    p.head("Abstract",12)
    p.p("Can a language model learn Go from its own games? Our primary experiment uses post-trained "
        "Qwen3.5-0.8B in an AlphaZero-style search. After a requested explanation, token scores give a policy "
        "and a value. Monte Carlo tree search plays one move. LoRA learns from visit counts and final "
        "outcomes. The planned test compares the player with its own start under equal search [34]. "
        +("The primary run is postponed before its matches. Neither earlier player beat its start [58]. "
          if data.get("postponement") else "")+
        "The original protocol separately asks how often a Base training seed improves "
        f"by at least {data['threshold']} percentage points against two fixed opponents [16][18]. "
        f"{c['evaluated']} of {c['jobs']} assignments have complete match records [20]. "
        +("The original registered result is pending." if not data["assessment"]["decisions"]["base-A"]["p"]
          else "Section 5 reports the preregistered test."),9.7,18)
    p.head("1   Motivation and contribution")
    p.p("After the pilot loss we prioritized a player that gives a reason and one move per turn. "
        "We ask whether it beats uniform random play before Go training and whether training lets it "
        "beat its own start with equal search. The earlier score-only comparisons and the original "
        "registered test retain their own criteria [16][18][20].")
    p.p("A better search algorithm can win more games without improving its underlying player. Conversely, "
        "a learned policy might reuse the results of earlier searches on unfamiliar positions. We separate "
        "these effects by matching openings, opponents, colors and initializations and by evaluating the same "
        "weights with and without lookahead [16].")
    p.p("The registered design proposes a comparison of two released language-model checkpoints, fresh random "
        "weights, two policy interfaces and two forms of early expert assistance. This is a proposed test of "
        "transfer and learning under a fixed budget. It does not claim priority for putting language models "
        "inside game search [2][3][4].")
    p.head("2   Related work")
    p.p("AlphaZero learns both a policy and a value from complete games [1]. Guo et al. used language-model "
        "suggestions in MiniGo search [2]. LoGos used expert annotations and evaluated candidate matching [3]. "
        "A public Qwen engineering project also tested complete small-board games after expert-assisted "
        "training [4]. These experiments differ in their targets, search cost and evaluation. Their reported "
        "scores do not supply a control for the intervention studied here.")
    p.p("Gumbel AlphaZero motivates a matched low-simulation comparison [5]. KataGo provides both lessons about "
        "efficient Go training [10] and a way to intervene on policy labels [11]. These interventions are "
        "scheduled separately from the initial pure self-play experiments.")

    p.page("Primary experiment   /   Language and search")
    p.head("Qwen as the policy and value network",17)
    p.p("Request an English explanation. Sample until the end marker, subject to context and memory. "
        "Replace the marker with each cue separately [34].")
    p.figure(assets/"language-az.png",638/1440)
    p.p("At the move cue, normalize token logits over legal points and pass. The two letters of each "
        "point form a single token with a leading space. At the outcome cue, normalize over win, draw "
        "and loss. Let w and l be the win and loss probabilities from the mover’s perspective [34][35].",9.6)
    p.formula("v = w − l          π(a) = N(a) / ∑ N(b)          loss = −∑ π(a) log p(a) + (v − z)²")
    p.p("Hu’s AlphaZero code [39] backs up signed values. Use root noise in self-play and sample "
        "from visits for 30 plies, then maximize visits. Matches always maximize visits without noise. "
        "Use replay and AdamW on LoRA with decoupled decay [38]. Gradients flow through the recorded "
        "reason but do not supervise the words or calibrate all three probabilities [1][7][34].",9.6)
    p.head("Which part does search play?",12)
    p.table(["System","Policy and value","Source of Go training","Choice"],
            [("Qwen language [34]","Shared vocabulary","Self-play, LoRA","MCTS"),
             ("AlphaZero [1]","One network","Self-play","MCTS"),
             ("AlphaGo Zero [37]","One network","Self-play","MCTS"),
             ("AlphaGo [36]","Separate networks","Expert play + self-play","MCTS + rollouts"),
             ("Qwen pilot [20]","Two new heads","Self-play, heads + LoRA","MCTS or direct")],
            [.245,.235,.31,.21],17,8.4)
    p.p("Only the first system generates text before scoring positions. Its primary screen requires "
        "a majority of outright wins over the initial export, then another majority on reserved openings. "
        "Uniform legal play is a separate baseline. A single seed cannot support a population claim [34].",9.4)
    p.p("Compare token probabilities with a planned written-score player. Each faces its own initial "
        "weights on separate openings [34][48].",9.4)
    if stopped:=data.get("stopped_language"):
        p.p(stopped["summary"]+" [34]",9.2)
    if hold:=data.get("postponement"):
        from .az_progress import cost_note

        p.page("Primary experiment   /   Evidence at postponement")
        p.head("What did self-play accomplish?",17)
        p.p(hold["summary"]+" [57][58]")
        p.head("Saved training data",12)
        p.table(["Block","Games finished","Moves","Simulations","Updates"],
                [(str(i),f"{done}/{total}",f"{moves:,}",f"{sims:,}",str(steps))
                 for i,(done,total,moves,sims,steps) in enumerate(hold["blocks"],1)],
                [.12,.26,.18,.24,.20])
        p.p(hold["detail"]+" Only completed games enter the replay pool. The learner waits for "
            "the whole group before drawing a batch [34][57].",9.6)
        p.p(data["az_first"]["summary"]+" [59]",9.6)
        p.head("Matches against the same Qwen before Go training",12)
        p.table(["Player","Updates","With search","Direct play"],
                [(r["label"],str(r["updates"]),r["search"],r["direct"])
                 for r in data["matches_summary"]["rows"] if r["search"]!="Pending"],
                [.41,.17,.22,.20],19,9)
        p.p("The table shows wins / draws / losses for the trained player. Both older players used "
            "additional Go output layers. Their losses motivated the token-based experiment. They "
            "cannot tell us how that new player will perform [20][58].",9.6)
        p.head("Cost and scope",12)
        p.p(hold["hardware"]+" "+cost_note(data["az_meter"])+" [20][57]",9.5)
        p.p("No completion date is set. Any later continuation would finish self-play, publish the "
            "checked weights, then compare them with the starting checkpoint under equal search. "
            "The written-score and conditional pass-target experiments have no match results [34][48][54].",9.5)
    if greedy:=data.get("greedy_language"):
        p.page("Primary experiment   /   First response")
        p.head("What did Qwen say before a move was played?",16)
        p.p(greedy["summary"]+" [40]")
        p.head("Black to move on an empty board",12)
        p.p("The prompt gives the board, rules and side to play. It asks for an analysis before scoring "
            "moves and the game outcome. Here is the full first response, preserving the model’s wording [40].")
        p.p(greedy["reason"],9.6,10,literal=True)
        p.head("Check against the board",12)
        p.p(greedy["check"]+" The scoring branches use the whole response. These observations cannot "
            "identify which words, if any, caused the high probability of passing [40].")
        p.table(["Output","Win","Draw","Loss","Value"],
                [("Black to move",*[f"{v:.2%}" for v in greedy["wdl"]],f"{greedy['value']:+.3f}")],
                [.32,.17,.17,.17,.17])
        p.head("Why the decoding procedure changed",12)
        p.p("Repetition appeared later in the tree. Stopping this attempt says nothing about the time "
            "to eventual termination. No incomplete response enters training. The next attempt sampled text "
            "using the model card settings, discouraging repeated tokens without imposing a length limit. "
            "Both prediction branches still read unmodified token scores [34][40][41].",9.6)
        if timing:=data.get("decode"):
            p.p(timing["summary"]+" [20]",9.2)
    if trial:=data.get("sampled_failure"):
        p.page("Primary experiment   /   Board interpretation")
        p.head("When sampling still misreads the board",16)
        p.p(trial["summary"]+" [42]")
        p.head("What the untrained Go player said",12)
        p.p("The empty board, rules and turn were the same as for the greedy trial. "
            "This is the public answer from the released language model before LoRA updates [40][42].")
        p.p(trial["reason"],9.3,10,literal=True)
        p.head("Check and prospective follow-up",12)
        p.p(trial["check"]+" The next attempt lists occupied intersections by color and states "
            "the last action in plain English. It keeps recent history and the same vocabulary "
            "readouts, sampler, MCTS and reward [34][43].",9.6)
        p.p("Finished sequences now leave the GPU cache when Qwen emits its stop token. "
            "A restart can retrieve a completed answer with matching weights, prompt and settings. "
            "The exposure to unfinished sequences means the observed lengths are censored. "
            "Neither this attempt nor the greedy run establishes a win rate [42][43].",9.6)
        if compact:=data.get("compact_decode"):
            p.p(compact["summary"]+" [43]",9.2)
        if widths:=data.get("input_widths"):
            p.p("The subsequent run also showed why long answers may need separate training calls. "
                +widths+" [34]",9)
        if partition:=data.get("partition"):
            p.page("Primary experiment   /   Inference cost")
            p.head("When answers end at different times",16)
            if schedule:=data.get("scheduling"):
                p.p(schedule+" [46]",9.8)
            p.p("Each live game can request only its current leaf. Once the network answers, the tree "
                "must update the visited path before choosing another leaf. Waiting for all games at "
                "every step can leave a single unfinished reply using the device [46].",9.6)
            p.head("Measuring the cost of a single decoder step",12)
            p.p(partition["summary"]+" [45]",9.6)
            padded = partition["modes"]["shared"]["times"]
            exact = partition["modes"]["exact"]["times"]
            rows = [(n,f"{prior:.2f}",f"{fixed[2]:.2f}",f"{current:.2f}","Yes" if same and change else "No")
                    for (n,prior,current,same,change),fixed in zip(exact,padded,strict=True)]
            p.table(["Active replies","Prior (ms)","Padded (ms)","Exact size (ms)","Exact size matched"],
                    rows,[.18,.16,.17,.22,.27],height=16)
            p.p("Prior time is measured in the exact-size trial. Padding time comes from its own trial. "
                "A match requires equality at that width in fixed and changing batches. Timing excludes "
                "capture, reordering and sampling. Padding was rejected and these times do not estimate "
                "a training speedup [45].",9)
            p.p("When one answer ends, another game may be ready for a new question. A separate GPU "
                "test evaluates reusing captures and joining histories. Different groups of real prompts "
                "can produce different rounding and thus different future tokens. The planned strength "
                "test uses the same scheduling rule for both players [46].",9.1)
            if flow:=data.get("flow"):
                p.p(flow["summary"]+" [46]",9.1)
    if cases:=data.get("early_passes"):
        p.page("Primary experiment   /   Two passes")
        p.head("When passing won and when it lost",16)
        p.p(cases["summary"]+" [47]",9.6)
        p.figure(assets/"early-passes.png",758/1440)
        p.p("The first pass gave the opponent the option of ending play with a winning score. The second pass "
            "actually ended the game. Search can back up this result exactly. The prose came before search "
            "and did not have to name the move selected. No expert or English reward was used [34][47].",9.4)
        game = cases["games"][0]
        p.head("The shorter game, both explanations in full",12)
        for key in ("prior","last"):
            row = game[key]
            p.p(f"{row['actor']} on move {row['ply']} · {row['tokens']} tokens · margin {row['score']:+g} [47]",
                9.2,color=GREEN)
            # Vera omits the nonbreaking hyphen. Only the PDF rendering uses an ordinary hyphen.
            p.p(row["answer"].replace("\u2011","-"),8.7,9,literal=True)
    if late:=data.get("late_passes"):
        p.page("Primary experiment   /   Second-pass decisions")
        p.head("Why a known losing pass can still win the visit count",15)
        p.p(late["summary"]+" "+late["method"]+" [53]",9.2)
        p.figure(assets/"late-passes.png",1039/1440)
        p.head("How the last search selected a losing move",11)
        p.p(late["cases"][-1]["mechanism"]+" [53]",9.6)
        p.p("The alternatives each received an estimate from the child position. None was played. "
            "Those estimates do not establish that any other move would have won [53].",9.6)
        p.head("A test of learning from proven outcomes",11)
        p.p("If this player fails either majority, retrain from the same initial export and first games. "
            "Remove proven losing passes from visit targets, emphasize endings early and play the second "
            "block with the updated network. A visited winning second pass gets full target mass. "
            "Qwen must still win under the original evaluation search. There is no solver in the match. "
            "This adapts ideas from CrazyAra and training on modified Racing Kings [54].",9.6)
        p.page("Primary experiment   /   Language and action")
        p.head("What Qwen said before each decision",15)
        p.p("These are the complete English answers from the preceding boards. The engine used the "
            "token probabilities that followed each answer to search. It did not parse a move from "
            "the English text. Each factual check below uses the game rules [53].",10)
        for row in late["cases"]:
            p.head(f"{row['actor']} · {row['action']} · {row['status']} · {row['tokens']} tokens",11)
            p.p(row["answer"],9.8,9,literal=True)
            p.p(row["issue"]+" [53]",9.6,color=GREEN,gap=13)
    if opening:=data.get("language_opening"):
        p.page("Primary experiment   /   First full search")
        p.head("From an English plan to one move",16)
        p.p(opening["summary"]+" [44]",9.5)
        p.figure(assets/"first-language.png",660/1440)
        p.p(opening["search"]+" [44]",9.3)
        p.head("The full explanation before search",12)
        p.p(opening["reason"],8.7,9,literal=True)
        p.p(opening["check"]+" [43][44]",9.1)
    p.page("Language comparison   /   Written scores")
    p.head("Can Qwen write the predictions as digits?",16)
    p.p("Both experiments let the post-trained model finish its English explanation. The primary player "
        "uses continuous probabilities over legal point names and outcome words. The second player must "
        "express every search input with a digit from its existing vocabulary. Limited precision can make "
        "different positions or different actions indistinguishable [34][48].",9.7)
    p.head("From an explanation to one move",12)
    p.table(["Step","Token probabilities","Written scores"],
            [("Shared input","Board, side and generated text","Identical question and sampler"),
             ("Cues supplied","Move and outcome separately","Ordered point labels, pass and outcome"),
             ("Model output","Point scores and three outcomes","One digit for each score and value"),
             ("Legal move prior","Softmax over legal point logits","Softmax over legal move digits"),
             ("Signed value","P(win) − P(loss)","(outcome digit − 4) / 4"),
             ("Search and action","PUCT visits, play one move","Same budget and decision rules")],
            [.20,.375,.425],19,8.35)
    p.p("After removing the final message marker, append a rating instruction and fixed labels for "
        "A1 through J9, pass and the outcome. Read the next-token logits at each label. The causal "
        "mask permits one forward pass. No earlier digit is fed back. The program parses the selected "
        "digit IDs and checks the resulting predictions. This can introduce sensitivity to label order. "
        "Separately querying each prefix agreed exactly on a synthetic causal decoder [48][52].",9.6)
    p.head("Why a surrogate gradient is needed",12)
    p.p("The largest logit selects the digit d, breaking a tie toward the lower digit. This selection "
        "has zero derivative almost everywhere. For each cue let r be the softmax over the nine digits "
        "and m the expected digit. The forward calculation uses the written digit. Its gradient uses m "
        "as a differentiable surrogate [49][50][64].",9.6)
    p.formula("m = ∑ k r(k)        d* = d + (m − stop_gradient(m))")
    p.p("For digit logit l(k), the substituted derivative is r(k)(k − m). The correction vanishes "
        "in the forward pass. The derivative is biased. The outcome derivative also includes the scale "
        "factor 1/4. The only targets are the search visit distribution and final signed score. No "
        "training target specifies what to write in English or which digit to choose [48][52].",9.6)
    p.p("The expected digit need not be the most probable one. ChessBench predicts distributions over "
        "engine-assessed action values [51]. Our move digits rate preferences, while only the outcome "
        "digit estimates game value. There are no expert labels. We measure rating ties, visit ties, "
        "the distribution of outcome digits and absolute differences from the expected digits [48].",9.5)
    p.head("Interpretation",12)
    p.p(data.get("numeric_status","Written score experiment pending.")+" [48][52]",9.6)
    p.p("Both players must beat their own starting weights under equal search and repeat that majority on "
        "reserved openings. Different opening families and self-play data prevent a causal comparison "
        "between these two runs. Uniform legal play is a separate reference [34][48].",9.5)
    from . import az_plots

    if preview:=data.get("terminal_preview"):
        p.page("Conditional experiment   /   Pass targets")
        p.head("When can the policy target be proved wrong?",15)
        p.p("The prospective protocol changes the learner only if the probability player misses an "
            "outright majority against its start in either panel. It keeps a fully searched first "
            "block from the same untrained Qwen and draws new samples. The updated actor plays "
            "the next block itself. Training and evaluation use the original search [54][56].",9.6)
        p.head("Training rule",12)
        p.p("Start with integer visits N(a). Assign the following weights w(a) before normalization. "
            "If a winning second pass was visited, keep only its visits. Otherwise discard visits to "
            "a pass proven to lose, whether immediately or because the opponent can pass to win. "
            "For other roots keep every visit, including possible draws [54].",9.6)
        # The embedded bold font lacks prime and set-membership glyphs.
        p.formula("π'(a) = N(a) w(a) / ∑ N(b) w(b)        w(a) = 0 or 1")
        p.p("Skip a missed winning second pass or a zero denominator. No extra search visit is created. "
            "The legal softmax still includes pass and the value target is the actual game outcome. "
            "The first half of the first block’s draws emphasizes positions after a pass and visited "
            "losing passes. Remaining draws use all eligible positions available so far [54].",9.6)
        p.head("What would change in the starting games?",12)
        p.p(preview["summary"]+" [56]",9.6)
        c = preview["sample"]
        p.table(["Eligible roots","Focused roots","Draws","Unique draws","Affected draws"],
                [(str(c["eligible"]),str(c["focused"]),str(c["draws"]),str(preview["distinct"]),
                  str(c["affected_draws"]))],[.21,.2,.16,.21,.22],20,8.5)
        p.p(f"The first {preview['focused']} draws use the focused pool. The sample includes "
            f"{c['draw_wins']} eventual wins, {c['draw_ties']} draws and {c['draw_losses']} losses "
            "for the mover. Repeated positions are intentionally counted. This can shift the value "
            "target distribution independently of policy changes [56].",9.6)
        p.head("What the comparison can establish",12)
        p.p("Use separate openings, both colors, the same search budget and exactly the same initial "
            "adapter. Test the final player only. Report uniform comparisons and losing passes at all "
            "opportunities, even after a failed screen. The curriculum and the policy change occur "
            "together. Any effect of either alone remains unidentified. The primary and conditional "
            "runs would share data and would not be independent replications [54][56].",9.6)
        if terminal:=data.get("terminal"):
            from .az_shared import detail
            for b,d in terminal["terminal_replay"].items():
                p.p(f"Training pool at block {b}. "+detail(d)+" [56]",8.5)
    for key in ("az","terminal","numbers"):
        if first:=data.get(key+"_first"):
            az_plots.first_pages(p,first,assets,complete=bool(data.get(key)))
        if r:=data.get(key):
            az_plots.pages(p,r,assets)
    p.page("Earlier protocol   /   Learning algorithm")
    p.head("3   Numerical model and self-play reinforcement learning")
    p.p("The model reads an absolute-color text board, turn, komi, board size, previous move and pass state. "
        "The referee retains the full history and masks illegal actions. The text decoder receives no teacher "
        "answer or future outcome. A fixed prompt ends in a move cue. A linear head reads the final hidden state "
        "and scores intersections plus pass. A second head predicts a scalar through tanh [6][17][21].")
    p.figure(assets/"architecture.png",748/1440)
    p.p("Figure 1. Pure training loop and separate frozen-player assessment. Updates use only the completed "
        "games from the current block. The evaluation runner has no path into the optimizer [18][22].",8.7,color=MUTED)
    p.head("3.1   Targets and updates",12)
    p.p(f"Let L be the legal moves, p the masked softmax, N(a) the visit count for root edge a, v the "
        f"predicted result and z the final outcome for the side to play. Each standard search makes "
        f"{trials} root traversals, counting repeats, after the initial root prediction. The training policy "
        "samples an action from the visit fractions at temperature one. Set z to +1 for a win, 0 for a draw "
        "and -1 for a loss. Ignoring separate weight decay, the per-position objective is [1][21]")
    p.formula("π(a) = N(a) / ∑ N(b)        loss = -∑ π(a) log p(a) + (v - z)²")
    p.p(f"Both sums range over L. Freeze the actor during collection, then uniformly shuffle complete-game "
        f"positions without replacement. Take one AdamW step per {train['batch']} examples. Discard the pool, "
        f"play with the updated actor and repeat for {train['blocks']} blocks. A longer game contributes more "
        "candidate positions. There is no model selection by match score [16][17].")
    p.p(f"Rank-{train['rank']} LoRA adapts full attention’s combined query and gate projection, its value "
        f"projection and linear attention’s fused QKV projection [7][66]. The backbone uses bfloat16. Rates are "
        f"{train['adapter_lr']:g} for adapters, {train['heads_lr']:g} for new heads and {train['full_lr']:g} "
        "for full text updates [17]. Pilot checks determine feasibility.")

    p.page("Experimental design")
    p.head("3.2   Search, game rules and matching",13)
    p.p("We enforce positional superko on placements, clear captured enemy groups before self-capture and "
        "end on two consecutive passes. Area scoring counts stones and surrounded empty points, with komi "
        "added to White. A second implementation replays the stones and checks area. The text alone cannot "
        "always resolve a history-dependent legality constraint [8][21][22].")
    p.p("Each traversal follows edges maximizing the expression below. Here t includes the initial prediction, "
        "P is the prior and Q* scales action returns to the range spanned by the parent and its visited "
        "children, assigning zero to unseen actions. Returns reverse sign on every backup [9][21].")
    p.formula(f"Q*(a) + ({s['pb_init']} + log(1 + (t + 1)/{s['pb_base']})) P(a) √t / (1 + N(a))")
    p.p(f"During self-play mix {100*s['noise_fraction']:.0f}% symmetric Dirichlet noise into the root prior, "
        f"with total concentration {s['concentration']:g}. The Gumbel comparison samples up to "
        f"{s['gumbel_candidates']} candidates and uses sequential halving with completed values. Its policy "
        "target excludes exploratory Gumbel noise. For searched evaluation every model uses standard PUCT, "
        "without exploration noise, and takes a most-visited move. Direct play takes a maximum legal logit [5][9][18].")
    p.head("4   Controlled comparisons")
    p.table(["Arm","Move output and update","Experience at block one"],[
        ("A","Go heads and LoRA","Own search and reward"),
        ("B","Tied move tokens and LoRA","Own search and reward"),
        ("H","Go heads, frozen Qwen","Own search and reward"),
        ("G","As A, Gumbel search","Own search and reward"),
        ("X","Full text model and heads","Own search and reward"),
        ("C, D","As A, B respectively","Teacher labels, original outcomes"),
        ("E, F","As A, B respectively","Teacher actions and outcomes")],[.13,.43,.44],20)
    p.p("Table 1. Both releases are scheduled for each row. Random starts compare initialization within A "
        "and X. A versus X changes both the trainable parameters and the optimizer implementation "
        "[16][17][66].",8.8,color=MUTED)
    p.p("We begin with post-trained A on 9×9. A timing-only pilot switches to 7×7 if the slowest of three "
        "groups of 16 complete games projects beyond eight hours for 16 groups. Komi is 7 or 9 respectively. "
        "The slowest examples-per-second rate times half an hour, rounded down to whole batches with a "
        "one-batch minimum, fixes the common volume. Study models start afresh [16][18].")
    p.p(f"Relabeling uses the paired pure arm's initial weights, states and selected order. A "
        f"{s['teacher_visits']}-visit teacher supplies legal normalized root edge counts. Imitation instead "
        "learns actual teacher moves and outcomes. Only the first block differs. The change in state "
        "distribution prevents interpreting imitation versus relabeling as a label-only effect [11][16].")

    p.page("Analysis and evidence")
    p.head("4.1   Endpoint and uncertainty",13)
    p.p(f"We test {games//4} legal held-out opening histories as both colors against a capture-first tactical bot "
        f"and UCT using {ev['uct_simulations']} traversals with uniform legal rollouts [12][16]. A win scores one, "
        "a draw half. Additional panels add uniform and eye-avoiding random play and then KataGo. Average "
        "its two budgets before averaging over the five opponents. The evaluation network is distinct from the "
        "teacher. Match openings and colors. KataGo query IDs do not fix its random stream [16][65].")
    p.formula(f"Gain (pp) = 100 (final match points - initial match points) / {games}")
    p.p(f"The original protocol tests whether more than half of new Base A seeds gain at least "
        f"{data['threshold']} percentage points in direct play. A one-sided exact binomial test at "
        f"{ev['alpha']} needs at least 13 of {n} successes, with a separate two-sided 95% exact interval "
        "[14][16][21]. Fewer leave the prediction unconfirmed. Games within a seed are dependent. Report "
        "positive and ten-point thresholds descriptively. A missing primary seed withholds the verdict.")
    p.p(f"Across starts and interventions, resample complete pairs {ev['bootstrap']:,} times for percentile "
        "intervals on mean differences. Post-minus-Base comparisons separate initial strength, final strength "
        "and gains. Intervals with few seeds can be unstable [13][21]. No development run counts toward inference.")
    p.head("5   Results and current evidence")
    p.p(findings(data)+" [19][20]")
    rows = []
    for arm in data["arms"]:
        rows.append((arm["id"],arm["label"],f"{arm['evaluated']}/{arm['jobs']}",
                     fmt(arm["puct"]),fmt(arm["direct"])))
    p.table(["Start and arm","Method","Seeds","Search gain","Direct gain"],rows,[.22,.31,.13,.17,.17],12.2,8)
    p.p("Table 2. Completed study seeds and mean changes on the primary opponent pair in percentage points. "
        "Pending cells have no eligible result. Controls appear separately from each released initialization. "
        "Full per-opponent, paired and threshold records accompany the study [20][24].",8.6,color=MUTED)

    p.page("Interpretation and diagnostics")
    p.head("5.1   One complete-game example",13)
    example = data["example"]
    frame = example["states"][max(0,len(example["states"])//2-1)]
    p.p(f"The illustration uses {example['label']} [19][20]. The marked point is the next recorded action. "
        "The displayed root belongs to the first game of a fixed block, independent of its winner.")
    p.figure(assets/"share.png",810/1440)
    moves = [coordinate(example["size"],x) for x in example["moves"]]
    p.p(f"Figure 2. {example['label']}. The recorded move is {frame['action']}. The completed trajectory has "
        f"{len(moves)} moves. The signed final margin for Black is {example['margin']:+d} after komi. "
        "Replay all moves in the explorer [25]. A single move has no assigned optimality label.",8.7,color=MUTED)
    p.head("6   Limitations, interpretation and conclusion",13)
    p.p("An improvement with search alone would be consistent with better values guiding lookahead but would "
        "leave direct policy improvement unestablished. A gain under random initialization would weaken a "
        "claim that pretraining is necessary. A change after expert imitation can reflect the different states "
        "visited. These are discriminating predictions, not mechanistic identifications [16].")
    p.p("Prior Go exposure is unknown. Short searches may amplify a miscalibrated value. Playing to two passes "
        "may reward exploiting a weak opponent's endgame errors. The analysis retains losses, draws and early "
        "passes, audits symmetry-related overlaps, and reports a sensitivity analysis without affected openings "
        "[15][16]. Neither human rank nor independent rule understanding follows from a panel score.")
    if not data["runs"]:
        p.p(forecast(data)+" [17][20]",9.2)
    if data["runs"]:
        from .diagnostics import interpretation, pilot_comparison, pilot_row

        latest = data["runs"][-1]
        p.page("Appendix   /   Learning diagnostics")
        p.head("Training behavior and parameter changes")
        p.p(interpretation(latest)+" [20][24][26]",9.6)
        p.figure(assets/"training.png",850/1440)
        p.p("Figure 3. Each point in the first row uses a new batch. Policy cross-entropy measures how "
            "surprising the target moves are under the legal policy. Mean squared error (MSE) measures "
            "distance from the signed outcome. The second row averages rewards over selected positions "
            "and counts distinct visited moves per searched root across complete games [20][26].",8.5,color=MUTED)
        p.head("Search and game behavior",12)
        blocks = latest["blocks"]
        total = sum(b["positions"] for b in blocks)
        passes = sum(b["passes"] for b in blocks)
        short = sum(b["two_pass_games"] for b in blocks)
        p.p(f"In {latest['id']}, {latest['games']:,} games contained {total:,} decisions. Of these, "
            f"{passes:,} were passes ({100*passes/total:.2f}%). In {short:,} games both players passed "
            "immediately. A short game can supply legal labels without establishing useful play. "
            "The policy and value losses mix changes in the weights and changes in the positions encountered [20].",9.4)
        p.head("Compute and projections",12)
        p.p((data.get("projection") or forecast(data))+" [17][20]",9.1)
        # A failed comparison has no measured speed ratio, even if the device completed warmup.
        if data.get("runtime",{}).get("failure"):
            p.p("The CUDA graph execution check stopped before paired speed measurements. "
                "Replay was disabled for the development pilot [18][20].",9.1)
        if original:=pilot_row(data):
            p.page("Appendix   /   Original development pilot")
            p.head("Training loss and strength can diverge")
            p.p(pilot_comparison(original)+" [20][24][26]")
            p.figure(assets/f"training-{original['id']}.png",850/1440)
            p.p(f"The complete training trajectory of {original['id']} uses the definitions in Figure 3. "
                "Each point in the first row uses a new minibatch. The second row summarizes each block. "
                "Actor weights change only after a block of games has finished [20][26].",8.7,color=MUTED)
            p.head("What the update checks establish",12)
            p.p(interpretation(original)+" [20][24][26]")
            p.p("The trained policy can agree with concentrated search targets even if those moves lead to "
                "poor play. These observations cannot separate inaccurate values, limited exploration and "
                "specialization to the evolving self-play opponent. We retain all games in the comparison "
                "against the starting checkpoint [16][20].")
        for index in range(0,len(data["runs"]),15):
            p.page("Appendix   /   Measured runs")
            p.head("Run-level observations and coverage")
            batch = data["runs"][index:index+15]
            for row in batch:
                outcome = ("Timing only. No matches." if row["kind"]=="timing" else
                           f"Search {scores(row,'puct')}. Direct {scores(row,'direct')}.")
                p.p(f"{row['id']}  /  {row['kind']}  /  {row['size']}×{row['size']}  /  {row['games']} games  /  "
                    f"{row['updates']} updates in {row['t']/60:.2f} min. {outcome}",8.6,gap=7)
            p.p("Development and timing records remain separate from Table 2. Minutes include measured block "
                "time only. Changes are in percentage points. Resources and raw records [20][24].",9,color=MUTED)
            if index==0:
                from .reports import resources

                p.head("Latest measurements",12)
                if data.get("snapshot"):
                    p.p("Operational snapshot. "+data["snapshot"]+" [20]",9)
                p.p("Training. "+resources(latest)+" [20]",9)
                if (ev:=latest.get("evaluation")) and "resources" in ev:
                    p.p("Evaluation. "+resources({"id":latest["id"],"resources":ev["resources"]})+" [20]",9)
    if data.get("decisions"):
        from .decision_report import manuscript as trace_page

        trace_page(p,data["decisions"],assets)
    if u:=data.get("uniform_audit"):
        from .uniform_report import paper as uniform_page

        uniform_page(p,u,assets)
    if data.get("duel"):
        from .duel_report import note as duel_note
        from .language_report import manuscript as language_page

        language_page(p,data)

        d = data["duel"]
        p.page("Appendix   /   Exploratory comparison")
        p.head("Trained Qwen against its initial checkpoint")
        p.p(duel_note(d)+" Both players start from the same post-trained Qwen release. The initial "
            "export contains randomly initialized Go heads and the initial adapters [20][24].")
        p.figure(assets/"head-to-head.png",564/1440)
        p.p("The trained player changes color on the same board. All outcomes score that player. "
            f"Both checkpoints use {d['trials']} search traversals per turn or both choose directly. "
            "Every column is a different development opening [20].",9,color=MUTED)
        if d.get("first_moves"):
            from .first_moves import note as opening_note

            p.p(opening_note(d["first_moves"])+" This does not isolate a move's effect on the game [20].",9.1)
        p.head("Schedule and interpretation",12)
        p.p("We added this comparison after both players lost every primary pilot match with search. "
            "The question was whether one could defeat the other despite that floor. We took the next "
            "four development openings within each depth, after the opening used in the pilot. "
            f"Of {len(d['openings'])} opening families, {d['overlap']['remaining']} remained after the "
            "training overlap check. Primary match scores and the registered decision stay unchanged [16][20].")
        for mode,label in (("puct","Search"),("direct","Direct")):
            s,t = d["scores"][mode],d["sensitivity"][mode]
            restricted = f"{t['points']:g}/{t['games']}" if t["games"] else "undefined"
            p.p(f"{label}. As Black the trained player scored {s['black']:g}/{s['games']//2}. "
                f"As White it scored {s['white']:g}/{s['games']//2}. The combined result after "
                f"excluding overlapping opening families was {restricted} [20].",9.6)
        p.p("A win over one specific opponent cannot establish general playing strength. These paired "
            "games share one training trajectory. They cannot provide an interval over new seeds [20].")
    if data.get("challenges"):
        from .challenge_report import manuscript as followups

        followups(p,data["challenges"],assets)
        from .endings import note as endings_note

        p.page("Error analysis")
        p.head("What did the players miss after a pass?",17)
        p.head("A post hoc intervention for both players",13)
        p.p("After a pass we checked whether passing again would immediately win for the next "
            "player. We replaced only the first such decision by either competitor. All earlier "
            "moves stay fixed. The resulting position is terminal, so this needs no prediction of "
            "future play. We checked each alternative score using sgfmill [20].")
        for r in [data["duel"],*data["challenges"]]:
            p.head(r.get("label","Post-trained pilot"),12)
            p.p(endings_note(r)+" [20]")
        p.p("This identifies missed wins conditional on the played histories. It cannot show "
            "what would happen if the players anticipated the rule or retrained with it. The main "
            "matches use the observed moves. The earlier intervention against bots modified only "
            "one player and addresses a different question [20].")
    measured = [r for r in data["runs"] if r.get("paired")]
    if measured:
        from .match_report import HEIGHT, note

        # Retain the full pilot separately once the latest measured model changes.
        pilot = next((r for r in measured if r["paired"].get("passes")),None)
        for row in ([pilot] if pilot and pilot is not measured[-1] else [])+[measured[-1]]:
            p.page("Appendix   /   Matched play")
            p.head("Paired decisions and results by opponent")
            p.p(f"The following {row['kind']} record uses {row['id']}. On the primary pair, "
                f"search play scored {scores(row,'puct')}. Direct play scored {scores(row,'direct')}. "
                "These are raw outcomes from one run. They cannot establish repeatability [16][20].",9.6)
            p.figure(assets/f"match-{row['id']}.png",HEIGHT/1440)
            p.p("The charts show each opponent setting separately. Colors swap within each opening. "
                "The example uses the first scheduled Black decision against the tactical bot. The displayed "
                "probability is the network prior for the chosen move. The value is the signed prediction "
                "before search. The observed move has no optimality label [20][24][26].",8.7,color=MUTED)
            if row["paired"].get("passes"):
                p.head("Exploratory ending intervention",12)
                p.p(note(row["paired"])+" The pass rule acts only on the evaluating player with the "
                    "opponent's recorded choices fixed up to the intervention. A gain in this replay "
                    "does not measure the effect of training with this rule [8][20][30].",9.7)
            p.head("What the comparison controls",12)
            p.p("Both checkpoints use the same fixed openings, sides, opponent settings and tie streams. "
                "The first action therefore has a common input. The games can diverge immediately. "
                "A later score difference cannot be attributed to the illustrated move alone [16][20].",9.6)
    replays = [r for r in data["runs"] if r.get("search_diagnostics",{}).get("early")]
    for index,row in enumerate(replays):
        from .search_report import note

        d = row["search_diagnostics"]
        blocks = d["early"]["blocks"]
        p.page("Appendix   /   Exploratory replay")
        p.head("What made the search revisit the same move?")
        p.p(note(d)+" [20][24][27]",9.8)
        p.figure(assets/f"search-{row['id']}.png",.5)
        p.p("Figure 4"+chr(97+index)+
            f". Each bar uses the same opening decisions within a block. All {sum(b['batches'] for b in blocks):,} "
            "batched predictions reproduce the recorded search. Only the middle bar intervenes, holding "
            "the prior, first move, visit penalty and tie stream fixed [20][24][26].",8.6,color=MUTED)
        p.head("A test at the second root selection",12)
        p.p("The first traversal selects from the noisy prior. Write v for the network value at the root and "
            "q for the return of that traversal from the root player's perspective. The updated parent mean "
            "is (v + q)/2. Parent-and-sibling scaling gives unseen actions zero and the visited edge a "
            "score that can reach one even for a small positive difference [9][27].",9.6)
        p.formula("g = (q − v)/2        value contribution = max(g, 0) / max(|g|, 1e-8)")
        p.p("Setting this contribution to zero measures whether the backed-up score was decisive at this "
            "selection. The last bar instead uses actual full-search counts. Every visit returning to the "
            "same edge gives the same policy target as one traversal, even if the search explores many "
            "continuations below that edge [5][9][27].",9.6)
        p.head("Scope of the evidence",12)
        p.p(f"The minimum number of legal actions across these opening decisions was "
            f"{min(b['minimum_legal'] for b in blocks)}. Moves are correlated within each game. We chose the "
            "analysis after observing low diversity in the timing run. No unobserved child is evaluated. "
            "The intervention cannot estimate the downstream effect of changing search, training or play. "
            "The registered Gumbel comparison and primary match test remain separate [16][20][27].",9.6)
    if data.get("recovery"):
        from .recovery import note as recovery_note

        d = data["recovery"]
        first = d["steps"][0]
        p.page("Appendix   /   Reproducibility")
        p.head("Sensitivity to resuming a saved training state")
        p.p(recovery_note(d)+" [20][28]")
        p.figure(assets/"recovery.png",535/1440)
        p.p("Figure 5. Each point compares the two attempts on one batch before updating. A logit is a "
            "move score before normalization. The left plot includes illegal moves to detect any change in "
            "network outputs. The right plot excludes them before choosing the highest score [26][28].",
            8.7,color=MUTED)
        p.head("What was recovered?",12)
        p.p(f"The last valid state preceded update {first['step']}. We restored trainable parameters, "
            "optimizer state, CPU and GPU random states and the selection order. We recomputed both "
            "losses independently using full saved games. The first repeated batch had a maximum absolute "
            f"logit difference of {first['logit']:.3g} and a value difference of {first['value']:.3g}. "
            f"The total gradient norms already differed by {first['grad_norm']:.3g} before clipping [28].",9.6)
        p.table(["Absolute difference","First retried batch","Largest observed","Last retried batch"],
                [(label,*(f"{r[key]:.5g}" for r in (first,d["peak"],d["steps"][-1])))
                 for label,key in [("Logit","logit"),("Value prediction","value"),("Cross-entropy","policy"),
                                   ("Outcome MSE","value_mse"),("Summed loss","loss"),("Gradient norm","grad_norm")]],
                [.31,.23,.23,.23],16,8.5)
        p.p("Table 3. Predictions use the maximum absolute difference within each batch. Losses and the "
            "gradient norm compare batch summaries. These paired differences concern one development "
            "sequence. No independent replication or strength estimate follows [20][28].",8.7,color=MUTED)
        p.head("Elapsed time and limits",12)
        p.p(f"Time from the last successful save to the failed write was {d['discarded_seconds']:.1f} s. "
            f"The interruption and reload took another {d['gap_seconds']+d['reload_seconds']:.1f} s. "
            f"The repeated work took {d['repeat_seconds']:.1f} s and is included once in retained training. "
            "Resource readings reset at restart. Neither the failed write nor the numerical differences "
            "can be attributed to a specific cause from this one observation [28].",9.5)
    if "restart" in data:
        from . import az_restart
        from .records import read_json

        record = read_json(az_restart.FILE)
        p.page("Appendix   /   Self-play recovery")
        p.head("Does a restart reproduce the next move?")
        p.p(data["restart"]+" [55]")
        p.p(az_restart.detail(record)+" [55]")
        rows,changed = [],set()
        for a,b in zip(record["prior"],record["restored"],strict=True):
            same = a["index"] not in changed
            if a["move"]!=b["move"]:
                changed.add(a["index"])
            rows.append((str(a["index"]),str(a["ply"]),"Yes" if same else "No",
                         coordinate(9,a["move"]),coordinate(9,b["move"]),
                         "Same" if a["visits"]==b["visits"] else "Different",
                         f"{a['value']:+.3f}",f"{b['value']:+.3f}"))
        p.table(["Game","Ply","Paired","Prior","Retry","Visits","Prior v","Retry v"],rows,
                [.11,.09,.13,.12,.12,.17,.13,.13],18,8.5)
        p.p("The table covers the first interruption. Game is the zero-based index in this batch. "
            "Paired requires the exact same history. "
            "Prior and retry show the two selected moves and v gives the signed mover prediction. "
            "Visits compares all edge counts, including unplayed moves. A player can make the same "
            "choice despite changes in the search [55].",9.6)
        p.head("Limits on reproducibility",12)
        p.p("The saved optimizer state and generated answers can be restored. Numerical readouts "
            "are recomputed and can vary as batching changes. Full precision arithmetic is used for "
            "the comparison of recorded values. Rounded display values can coincide. The interrupted "
            "trajectory supplies no test result. These differences do not establish which player "
            "is stronger or which calculation changed the action [55].",9.6)
    if data.get("fit"):
        from .fit_report import COMPARISONS
        from .fit_report import note as fit_note

        d = data["fit"]
        s = d["summary"]
        p.page("Appendix   /   Optimization check")
        p.head("Can the initial player fit a small fixed sample?")
        p.p(fit_note(d)+" [20][29]")
        p.figure(assets/"fit.png",535/1440)
        p.p("Figure 6. The maximum over positions after each update, including the untrained origin. "
            "The position with the highest error can change at each step. The final update alone decides "
            "whether every example meets both thresholds [29].",8.7,color=MUTED)
        p.head("Control, initialization and fixed endpoint",12)
        keys = ("policy","kl","max_kl","value_mse","max_value_error")
        p.table(["Prediction","CE","Mean KL","Max KL","MSE","Max error"],
                [(label,*(f"{s[k][name]:.4g}" for name in keys)) for label,k in COMPARISONS],
                [.31,.12,.14,.14,.13,.16],17,8.5)
        p.p("Table 4. Policy cross-entropy (CE) and excess over the target entropy (KL), in nats. "
            "MSE and maximum absolute error compare estimated values to actual signed outcomes. "
            "The uniform policy gives equal probability to each legal move and predicts a draw [20][29].",
            8.7,color=MUTED)
        p.p(f"We required every final KL to be at most {s['kl_limit']:.2f} and every absolute outcome "
            f"error at most {s['value_limit']:.2f}. The initial gradient norms for the two output matrices "
            f"were {d['policy_grad']:.4g} for policy and {d['value_grad']:.4g} for value [20][29].",9.6)
        p.head("Predictions for the individual boards",12)
        p.table(["Board","Initial move","Final move","Initial value","Final value","Outcome"],
                [(i,r["initial_move"],r["final_move"],f"{r['initial_value']:+.4f}",f"{r['final_value']:+.4f}",
                  f"{r['outcome']:+d}") for i,r in enumerate(d["positions"],1)],
                [.12,.18,.17,.19,.18,.16],17,8.5)
        p.p("Table 5. Rows follow the original encounter order among the selected examples. Moves are "
            "legal argmax choices. Full visit targets and text boards accompany the archive [20][24]. "
            "We intentionally balanced player color and result. This check uses a fresh optimizer on the "
            "initial weights. No later player starts from its output [29].",8.7,color=MUTED)
    if data.get("values"):
        from .value_report import KINDS, totals
        from .value_report import note as value_note

        d = data["values"]
        t = totals(d)
        f = t["first"]
        p.page("Appendix   /   Pilot outcome estimates")
        p.head("When can the player end the game with a win?")
        p.p(value_note(d)+" [20][30]",9.6)
        p.figure(assets/"values.png",615/1440)
        p.p("Mean squared error relative to the signed outcome, averaged within games and then over "
            "games in each block. The opening subset reduces the weight of later positions. Colors and "
            "draw rates can vary between blocks. The hindsight reference uses the average Black result "
            "for the current block, reversing sign for White [1][20][30].",8.7,color=MUTED)
        p.head("Search and immediate decisions",12)
        p.p(f"The raw root prediction v counts once. Each of the {d['trials']} simulations contributes "
            "one return signed for the player to move. The final root mean therefore equals the sum of "
            "v and the visit-weighted edge returns divided by one plus the traversal count [9][30]. "
            "After a pass, the rules already determine what another pass would score [8].",9.6)
        p.table(["Pass result","Available","Visited","Played","Forced"],
                [(k.title(),*(t[k][name] for name in ("opportunities","visited","played","forced")))
                 for k in KINDS],[.28,.19,.18,.18,.17],17,8.5)
        p.p("Every visited second pass had the correct terminal return. Opportunities repeat within games. "
            "They depend on the states each actor reached, including its response to earlier passes [20][30].",
            8.7,color=MUTED)
        p.head("Taking the first winning second pass",12)
        p.p(f"In {f['none']} games neither side had a winning second pass. In {f['taken']} the mover took "
            f"the first such win, and in {f['delayed']} the mover won later. In the remaining games we can "
            "verify the changed result by scoring the unchanged prefix plus one pass. This post hoc "
            "intervention does not estimate what the model would learn with the rule enabled. The registered "
            "players and scores are unchanged [8][16][20][30].",9.6)
    if data.get("draws"):
        from .draw_scores import FIRST, LAST
        from .draw_scores import note as draw_note

        d = data["draws"]
        p.page("Appendix   /   Self-play scores")
        p.head("When can passes account for the final score?")
        p.p(draw_note(d)+" [20][33]")
        p.figure(assets/"draws.png",610/1440)
        p.p("The first draw of each kind in block and game order. A turn is either a stone placement or "
            "a pass. A point is awarded to a color if occupied by it or if empty and connected through "
            "empty points to that color alone [8][24][33].",8.7,color=MUTED)
        p.head("An accounting identity",12)
        p.p("For each side, subtract passes from turns to count stones placed. Subtract all stones removed, "
            "including self-captures, to obtain the final number of stones. Add empty points awarded, "
            "then give White komi. With neither removals nor empty points awarded, a tie requires Black "
            "to have placed exactly as many extra stones as White received in komi [8][17][33].",9.6)
        fields = ("games","draws","neither","selected_draws","selected")
        counts = []
        for lo,hi in [(1,FIRST-1),(FIRST,LAST)]:
            group = [r for r in d["blocks"] if lo<=r["block"]<=hi]
            results = [f"{sum(r[k] for r in group):,}" for k in fields] if group else ["—"]*len(fields)
            counts.append((f"{lo}–{hi}",len(group),*results))
        p.table(["Window","Blocks seen","Games","Draws","Both","Zero targets","Selected"],counts,
                [.13,.18,.13,.12,.1,.18,.16],19,8.5)
        p.p("Both counts draws with neither a stone lost nor an empty point scored. Zero targets counts "
            "sampled training positions from draws. A long game contributes more candidate positions "
            "than a short one. No selected position enters the calculation as a separate game [20][33].",
            8.7,color=MUTED)
        p.head("Timing and uncertainty",12)
        p.p(f"The first {FIRST-2} blocks motivated the question. Block {FIRST-1} was in progress when "
            f"we recorded the prediction that a strict majority of drawn games in blocks {FIRST}–{LAST} "
            "would satisfy both conditions. We require the whole window and at least one draw. The same "
            "model evolves throughout this pilot. The count cannot measure repeatability across training "
            "seeds, establish strategic intent or show an advantage against fixed opponents [16][33].",9.6)
    if data.get("batches"):
        from .batch_report import note as batch_note

        d = data["batches"]
        p.page("Appendix   /   Numerical reproducibility")
        p.head("Repeated inputs during search")
        p.p(batch_note(d)+" [20][31]")
        p.head("Exact replay under each frozen actor",12)
        p.p("The verifier regenerates each search with the logged predictions in their original order. "
            "It checks the prompt of every root and leaf. Regenerated moves, visits and game records "
            "match the published pilot prefix. Within each block, we compare every repeated prompt "
            "with its first occurrence. A change means any numerical difference in the move scores or "
            "the value. For the greedy choice we apply the current node’s full legal mask to both "
            "prediction vectors before comparing their sets of best moves [8][24][31].",9.6)
        fields = ("block","calls","inputs","repeat","changed","disjoint","same_size","same_changed")
        p.table(["Block","Calls","Inputs","Repeats","Changed","Disjoint","Same size","Changed"],
                [[f"{b.get(k,0):,}" for k in fields] for b in d["blocks"]],
                [.09,.10,.12,.13,.14,.12,.16,.14],17,8.5)
        p.p("Disjoint means no best legal move in common. The final two columns start a different "
            "reference for each prompt and batch size. Each comparison includes within-call repetitions. "
            "Observations are dependent within games and trees [31].",8.7,color=MUTED)
        p.head("Intervals between consecutive prediction records",12)
        p.p("The interval assigned to a call runs from the preceding prediction record to the current "
            "record, provided the two events were adjacent. This includes search, tokenization and "
            "logging. The timing measures end-to-end behavior on the local machine [20][31].",9.6)
        # Pair columns for compact display. Row order is ascending down each side.
        timing = [(v["n"],f"{v['count']:,}",f"{v['median_ms']:g}") for v in d["timing"]]
        mid = (len(timing)+1)//2
        if len(timing)%2:
            timing.append(("","",""))
        p.table(["Boards","Intervals","Median (ms)"]*2,
                [a+b for a,b in zip(timing[:mid],timing[mid:],strict=True)],
                [.12,.17,.21]*2,16,8.5)
        p.head("Consequence for the study",12)
        p.p("The pilot provides a counterexample to exact reuse based only on the prompt. "
            "The original procedure remains in place. The number of active games, input padding and "
            "batch composition vary together. Floating-point operations can differ between batched "
            "and sliced execution [32]. This post hoc observation identifies neither a specific "
            "kernel nor a change in match strength. A separate intervention would be needed to "
            "test the effect of replacing predictions inside the search [16][31].",9.6)
    if review:=data.get("review"):
        from .review_evidence import readout_rows

        p.page("Appendix   /   Independent CPU review")
        p.head("What the archived experiments establish",16)
        p.p("The two numerical pilots lost to their own starting checkpoints under equal search. "
            "They used different openings, training budgets and seeds. These matches cannot rank "
            "the two releases. The original seed-level test and the language comparison were both "
            "pending at the review date [60][63][65][67].")
        p.head("Do the referee and the training records agree?",12)
        p.p(f"Replay checked {review['games']:,} complete games, including {review['matches']:,} matches. "
            f"Legal moves, termination and scores agreed. Given the recorded model outputs, recomputing "
            f"the losses on {review['draws']:,} training draws across {review['updates']:,} retained steps "
            f"gave a maximum absolute error of {review['max_error']:.3g} in step means [60][61].")
        p.p(f"At {review['visited_second_pass']:,} roots search visited a game-ending pass. "
            f"The value of that action always agreed with the signed result. On {review['played_known_loss']:,} "
            f"turns the player passed into a known loss despite legal placements. Sampling from visits "
            f"accounted for {review['sampled_known_loss']:,} cases and choosing a most visited move "
            f"accounted for {review['greedy_known_loss']:,}. A placement could still have lost. Counts "
            "combine self-play and matches and cannot estimate a causal effect [61].")
        p.head("Archived CPU predictions",12)
        p.p("Unverified in this audit. The record gives differences but lacks the full CPU vectors. "
            "These cases use fixed explanations [44][53][62][68]. The top columns identify the highest "
            "scoring legal move before search. TV is half the sum of absolute probability differences. "
            "Value and maximum logit errors are absolute differences.",9.6)
        p.table(["Adapter","Ply","Top","CPU top","Move TV","WDL TV","Value","Logit","Flag"],
                readout_rows(review),[.116,.065,.09,.12,.128,.128,.125,.125,.103],18,8)
        p.p("WDL refers to the win, draw and loss distribution. Flag either TV above 0.05 or a value "
            "error above 0.10. These practical thresholds were recorded before CPU inference [62]. "
            "The examples were chosen for illustration. Their scores do not establish numerical "
            "equivalence, truthful explanations or better play. The unpublished local adapter files "
            "are required for this check.",9.6)
        p.head("What remains uncertain?",12)
        p.p("Resampling openings preserves both colors but cannot measure variability across training "
            "runs. Neither pilot won a searched majority when any one opening length was omitted. "
            "No exact trained-player root prompt matched a retained training input. This retrospective "
            "check excludes leaves and pretraining [65]. No completed ablation isolates the explanation, "
            "curriculum or architecture. The original direct-play test remains open [16][60][63].",9.6)
    p.page("Appendix   /   Sources")
    p.head("Reproducibility and references")
    p.p("Click the citations or entries to open each source. Exact checkpoint IDs, source code, licenses and "
        "data paths are in the linked protocol, review and release records. All tables and figures are built "
        "from the same checked-in evidence [19][20][22].",9)
    for i,(label,url) in enumerate(REFS,1):
        if i>1 and (i-1)%27==0:
            p.page("Appendix   /   Sources")
            p.head("Further sources and experimental records")
        p.y += 14
        text = f"[{i}]  {label}"
        size = min(9.4,9.4*p.w/stringWidth(text,"Body",9.4))
        p.text(p.left,p.y,text,size,"Body",GREEN)
        p.c.linkURL(url,(p.left,p.height-p.y-3,p.left+p.w,p.height-p.y+9),relative=0,thickness=0)
        # Reserve the bottom of the page for both disclosure paragraphs.
        p.y += 1.15
    p.y += 15
    p.head("Research transparency",11)
    p.p("The preregistration predates model inference. The execution-order amendment preserves the direct "
        "endpoint. The public review and dated artifacts distinguish scripted tests, development observations "
        "and the registered study [16][18][19][20].",9.1)
    p.head("AI disclosure",11)
    p.p("Codex wrote this codebase and paper. A human provided the exact specification that Codex executed. "
        "Human cleanup and rewriting are in progress.",9.1)
    p.finish()
