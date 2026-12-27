"""Report the fixed-batch development check separately from held-out playing strength."""
from .fit_check import assess, check
from .go import coordinate
from .registry import DESIGN

COMPARISONS = (("Uniform moves, value zero","uniform"),("Initial player","reference"),("Final fit","final"))


def compact(d):
    """The first prediction precedes step one. The final prediction follows the last step."""
    check(d)
    s = d["summary"]
    metrics = []
    for i, observation in enumerate([*d["trace"],d["final"]]):
        score = assess(d["rows"],observation)
        metrics.append({"step":i,**{k:score[k] for k in ("max_kl","max_value_error")}})
    positions = []
    for i,r in enumerate(d["rows"]):
        moves = [f"{coordinate(d['size'],j)} {v:.4g}" for j,v in enumerate(r["target"]) if v]
        positions.append({"id":r["id"],"prompt":r["prompt"],"target":", ".join(moves),
                          "outcome":r["outcome"],"initial_value":d["trace"][0]["values"][i],
                          "final_value":d["final"]["values"][i],
                          "initial_move":coordinate(d["size"],s["reference"]["action"][i]),
                          "final_move":coordinate(d["size"],s["final"]["action"][i])})
    first = d["trace"][0]["metrics"]
    return {**{k:d[k] for k in ("summary","id","source_run","at","revision","resources")},
            "positions":positions,"metrics":metrics,"policy_grad":first["policy_grad"],
            "value_grad":first["value_grad"]}


def note(d):
    """Success or failure refers only to the scheduled memorization test."""
    s = d["summary"]
    verdict = "met" if s["pass"] else "did not meet"
    return (f"The initial post-trained player {verdict} the fixed-batch criteria after {s['updates']} updates "
            f"on {len(d['positions'])} positions. The largest policy KL was {s['final']['max_kl']:.4g} nats "
            f"and the largest absolute outcome error was {s['final']['max_value_error']:.4g}. "
            "These positions were used for training. The test measures memorization.")


def figure(d):
    """Show every update and the original initialization. Use the same axes as the learning plots."""
    from .diagnostics import panel
    from .visuals import CREAM, GREEN, INK, MINT, PAPER, RUST, Sheet

    s = Sheet(1440,535,CREAM)
    s.rect(0,0,1440,118,INK)
    s.label(48,49,"DEVELOPMENT   /   FIXED BATCH",20,MINT,True)
    s.label(48,93,"Could the player learn the same boards?",34,PAPER,True,1170)
    panel(s,45,143,d,"max_kl","Largest policy KL","nats",GREEN,first=0)
    panel(s,737,143,d,"max_value_error","Largest absolute outcome error","error",RUST,first=0)
    s.label(48,484,"Update zero is the initial player. Each curve shows the worst error in the batch.",
            22,INK,True,1340)
    s.label(48,514,"The final update decides the fit check. No position here measures generalization.",
            20,INK,width=1340)
    return s.raster()


def write(d,folder):
    """Preserve each exact input and the soft target. A tied maximum uses the first legal index."""
    from .reports import resources, save

    s = d["summary"]
    rows = ["| Prediction | Policy CE | Mean KL | Worst KL | Outcome MSE | Worst absolute error |",
            "|---|---:|---:|---:|---:|"]
    for title,key in COMPARISONS:
        entries = [s[key][k] for k in ("policy","kl","max_kl","value_mse","max_value_error")]
        rows.append(f"| {title} | "+" | ".join(f"{v:.6g}" for v in entries)+" |")
    boards = []
    for i,r in enumerate(d["positions"]):
        boards.append(f"### {r['id']}\n\n```text\n{r['prompt'].rstrip()}\n```\n\n"
                      f"Search target {r['target']}. Signed outcome {r['outcome']:+d}. "
                      f"Initial choice {r['initial_move']} with value {r['initial_value']:+.5f}. "
                      f"Final choice {r['final_move']} with value {r['final_value']:+.5f}. "
                      f"Final KL {s['final']['position_kl'][i]:.5g} nats. "
                      f"Absolute outcome error {s['final']['value_error'][i]:.5g}.")
    source = f"https://github.com/{DESIGN['github']}/tree/{d['revision']}"
    save(folder/"experiment.md",f"""# Can the initial player memorize a balanced sample?

{note(d)}

[Prospective criteria](../../reviews/07-fixed-batch.md) · [Raw predictions](../../../results/checks/fixed-batch.json) · [Source]({source}) · [Pilot](../{d['source_run']}/experiment.md) · [Lessons](learnings.md)

![Maximum errors across the fixed positions](../../../docs/assets/fit.png)

We restored the pilot's initial adapters and heads on the same frozen Qwen decoder. A fresh optimizer repeatedly fitted the same first-block search targets and terminal outcomes. Each player color has both signs of reward. This rules out predicting the outcome perfectly from color alone. The examples entered no study initialization. [Procedure](../../../src/go_study/fit_run.py).

{chr(10).join(rows)}

The move distribution is normalized over legal actions only. Cross-entropy (CE) includes the uncertainty of the target distribution. KL is the excess over target entropy, in natural-log units. Mean squared error (MSE) measures the value error against the signed game result. A uniform baseline assigns the same probability to every legal move and predicts zero value. Its top move is undefined up to ties. [Equations](../../reviews/07-fixed-batch.md).

Both head gradients must be finite and positive in norm. The initial policy and value gradient norms were {d['policy_grad']:.6g} and {d['value_grad']:.6g}. Every final KL must be at most {s['kl_limit']:.2f} and every absolute outcome error at most {s['value_limit']:.2f}. The largest absolute loss reconstruction error was {max(s['maximum_loss_error'].values()):.3g}. Elapsed time in the final process was {d['resources']['elapsed_s']:.1f} seconds including model loading, optimization and a fresh reload.

{resources(d)}

{(chr(10)*2).join(boards)}
""")
    lesson = ("The check shows that the optimizer can fit these labels. A weak match score could still "
              "reflect limited exploration, poor targets or a failure to generalize." if s["pass"] else
              "The fixed endpoint missed at least one criterion. Inspect each board and gradient before "
              "attributing a failure to optimization, representation or targets. Retain the original endpoint.")
    save(folder/"learnings.md",f"# Fixed-batch observations\n\n{note(d)}\n\n{lesson}\n\n"
         "[Every prediction and criterion](experiment.md) · [Prior rationale](../../reviews/07-fixed-batch.md)")
