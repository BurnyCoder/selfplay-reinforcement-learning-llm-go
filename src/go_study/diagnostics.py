"""Measured loss and self-play diagnostics. Keep updates distinct from independent matches.

Use the same Sheet and color palette as the manuscript diagrams. No smoothing,
truncation to the observed minimum or imputation of non-search blocks.
"""
import math

from .registry import DESIGN
from .visuals import CREAM, GREEN, INK, MINT, MUTED, PAPER, RUST, Sheet

BLOCK = ("mean_reward","mean_visited")


def series(row,key):
    """Use actual step or block indices so missing support cannot shift a curve left."""
    index,source = ("block","blocks") if key in BLOCK else ("step","metrics")
    return [(v[index],v[key]) for v in row[source] if v.get(key) is not None]


def interpretation(row):
    """Verification of parameter movement is independent of head-to-head strength."""
    audit = row["audit"]
    check = audit["replay"]
    final = audit["changes"]["final"]
    verified = (f"Replaying {check['examples']:,} positions reproduced the policy and value losses for "
                f"{check['steps']:,} updates. Maximum absolute error across both terms and their sum "
                f"was {max(check['maximum_error'].values()):.3g}.")
    words = [verified]
    if "adapters" in final:
        a = final["adapters"]
        words.append(f"The effective LoRA update changed {a['changed']} of {a['modules']} adapted matrices.")
    elif "text" in final:
        a = final["text"]
        words.append(f"{a['changed']:,} of {a['parameters']:,} trainable text parameters changed.")
    else:
        words.append("The text decoder stayed frozen by design.")
    heads = [final[name] for name in ("policy","value") if name in final]
    words.append(f"Go output layers changed in {sum(h['changed'] for h in heads):,} of "
                 f"{sum(h['parameters'] for h in heads):,} entries.")
    return " ".join(words)


def panel(s,x,y,row,key,title,unit,color,first=1):
    """Label both axes. Preserve the whole signed range and the simulation limit."""
    s.rect(x,y,657,298,PAPER,14)
    s.label(x+23,y+40,title,25,INK,True,410)
    s.label(x+592,y+39,unit,18,MUTED,center=True)
    pairs = series(row,key)
    if not pairs:
        s.label(x+329,y+160,"No observations",22,MUTED,center=True)
        return
    low = -1 if key=="mean_reward" else 0
    high = (1 if key=="mean_reward" else DESIGN["search"]["simulations"] if key=="mean_visited"
            else max(.5,math.ceil(max(v for _,v in pairs)*2)/2))
    n = len(row["blocks"]) if key in BLOCK else len(row["metrics"])
    left,right,bottom = x+79,x+623,y+224

    def px(t):
        return left+(right-left)*((t-first)/(n-1) if n>1 else .5)

    def py(v):
        return bottom-150*(v-low)/(high-low)

    for fraction in (0,.5,1.):
        v = low+(high-low)*fraction
        text = f"{v:g}"
        s.label(x+39,py(v)+6,text,18,MUTED,width=60,center=True)
        s.line(left,py(v),right,py(v),"#a1b7b2" if v==0 else "#dce6e2",1.5)
    for i in sorted({first,first+round((n-1)/2),first+n-1}):
        s.label(px(i),bottom+26,f"{i:,}",18,MUTED,center=True)
    s.label(x+352,y+282,"Training block" if key in BLOCK else "Optimizer update",18,INK,center=True)
    previous = None
    for i,v in pairs:
        if previous is not None and previous[0]==i-1:
            s.line(px(i-1),py(previous[1]),px(i),py(v),color,2.4)
        if len(pairs)<250:
            s.dot(px(i),py(v),4 if n<=20 else 2,color)
        previous = i,v


def chart(row):
    """One figure per active release. Both colors' rewards are deliberately shown together."""
    s = Sheet(1440,850,CREAM)
    s.rect(0,0,1440,118,INK)
    s.label(48,49,"SELF-PLAY   /   "+row["kind"].upper(),20,MINT,True)
    s.label(48,93,row["id"],34,PAPER,True,800)
    s.label(935,76,f"{row['games']:,} games   /   {row['updates']:,} updates",26,PAPER,True,455)
    for i,(key,title,unit,color) in enumerate((
        ("policy","Policy cross-entropy","nats",GREEN),
        ("value_mse","Value prediction","MSE",RUST),
        ("mean_reward","Mean signed reward","±1",RUST),
        ("mean_visited","Mean distinct root moves","count",GREEN))):
        panel(s,45+(i%2)*692,143+(i//2)*318,row,key,title,unit,color)
    s.label(48,804,"Signed rewards include both colors. A value near zero can occur for weak or strong play.",
            22,INK,True,1340)
    s.label(48,833,"The losses use different positions at each update. Only separate matches measure playing strength.",
            20,MUTED,width=1340)
    return s.raster()


def gallery(rows,folder):
    """Keep immutable per-run names and the existing latest-curve URL."""
    from shutil import copyfile

    for r in rows:
        chart(r).save(folder/f"training-{r['id']}.png")
    if rows:
        copyfile(folder/f"training-{rows[-1]['id']}.png",folder/"training.png")


def pilot_row(data):
    """Give the original paired pilot a persistent panel once a later run becomes current."""
    name = data.get("duel",{}).get("source")
    return next((r for r in data["runs"][:-1] if r["id"]==name),None)


def pilot_comparison(r):
    """Use all updates within the first and last blocks, with no smoothing or step selection."""
    from statistics import mean

    def mean_loss(block):
        return mean(m["loss"] for m in r["metrics"] if m["block"]==block["block"])

    start,end = r["blocks"][0],r["blocks"][-1]
    return (f"The pilot's mean training loss fell from {mean_loss(start):.3f} in the first block "
            f"to {mean_loss(end):.3f} in the last. Average self-play game length changed from "
            f"{start['mean_length']:.1f} to {end['mean_length']:.1f} moves. The training positions "
            "changed with the player. A smaller loss on its own games did not predict a win "
            "against its starting weights with equal search.")
