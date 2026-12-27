"""Present the random-opponent evidence separately from Qwen checkpoint pairs."""
from .challenge_report import record
from .uniform_audit import FILE, RAW


def lines(d):
    """Preserve unequal denominators across actors and the four observed experimental settings."""
    table = []
    for row in d["table"]:
        label = ("Start" if row["checkpoint"]=="start" else "Final")+(" + search" if row["mode"]=="puct" else " direct")
        table.append([label,record(row),f"{row['passes']}/{row['player']}",
                      f"{row['bot_passes']}/{row['bot']}",f"{row['uniform_on_player']:.2f}",row["behind"],row["capture"]])
    return table


def note(d):
    r = d["table"][1]
    return (f"The earlier post-trained player lost all {r['losses']} searched games against a uniform random bot. "
            f"Qwen passed on {r['passes']}/{r['player']} turns with a choice ({r['passes']/r['player']:.1%}). "
            f"The bot passed on {r['bot_passes']}/{r['bot']} ({r['bot_passes']/r['bot']:.1%}). "
            f"On Qwen’s exact positions, one independent uniform choice per turn would give "
            f"{r['uniform_on_player']:.2f} expected passes. Qwen was behind on the current area count for "
            f"{r['behind']} passes. On {r['capture']} it could have captured a stone. Those counts can overlap.")


def story(d):
    t = d["trial"]
    return (f"Black was {-t['margin']} points behind on turn {t['ply']}. White had passed. "
            f"Qwen assigned pass {t['prior']:.2%} before search. All {t['visits']} simulations tried pass. "
            f"Every one correctly returned a loss. The old selection rule gave that loss and every untried "
            f"move the same normalized value of zero. The prior then decided the choice. Black passed and "
            f"lost with {t['placements']} legal placements available. Keeping all else fixed and using −1 for "
            f"that loss makes the second simulation try {t['alternative']}. The eventual result is unknown.")


def check(d):
    """Keep the one-variable diagnostic separate from a replay with the entire newer search rule."""
    t = d["trial"]
    return (f"The older PUCT rule gave pass a score of {t['old_pass']:+.5f} on traversal two. "
            f"Using the raw signed value changes its score to {t['signed_pass']:+.5f}. "
            f"{t['alternative']}, the next highest prior ({t['other_prior']:.3%}), scores "
            f"{t['signed_other']:+.5f}. The current AlphaZero search also tries {t['alternative']} second "
            "on these frozen inputs. Neither calculation used the new language model or continued play.")


def simulation(raw):
    """Reuse the actual old prior, while replacing all unknown nonterminal estimates explicitly."""
    from .az_passes import stress

    rows = stress(raw)
    loss,neutral,win = rows
    return {"columns":["Assumed value for Black","Pass visits","Top placement visits","Selected"],
            "rows":[[f"{r['for_root']:+d}",r["pass_visits"],r["best_other"],r["action"]] for r in rows],
            "note":(f"Simulation only. Keep the old board and prior. Give every newly evaluated nonterminal "
                    f"position the same hypothetical value for Black and equal move priors. Keep exact terminal "
                    f"scores. Under the new search rule, the losing pass can get at most {loss['limit']} of "
                    f"{loss['budget']} visits here. With neutral estimates it still leads "
                    f"{neutral['pass_visits']} to {neutral['best_other']}. With estimates of a Black win, "
                    f"{win['action']} leads {win['best_other']} to {win['pass_visits']}. "
                    "These are sensitivity checks. No new Qwen game was played.")}


def figure(d):
    """Contrast the played terminal board with every one-move capture, without forecasting a winner."""
    from .visuals import CREAM, GREEN, INK, MINT, OCHRE, PAPER, RUST, Sheet, board

    t = d["trial"]
    s = Sheet(1440,724,CREAM)
    s.rect(0,0,1440,100,INK)
    s.label(42,40,"RANDOM OPPONENT    /    EARLIER GO HEADS   ·   BLACK TO PLAY",19,MINT,True)
    s.label(42,80,f"White just passed. Why did Black pass too on turn {t['ply']}?",31,PAPER,True)
    for i,r in enumerate([t,*t["choices"]]):
        x = i*464+32
        center = x+220
        s.rect(x,122,440,528,PAPER,14)
        s.label(center,163,"Played   ·   pass" if not i else f"Alternative   ·   {r['action']}",25,
                RUST if not i else GREEN,True,405,True)
        board(s,center-163,184,326,r)
        change = f"{t['visits']} visits, all losses" if not i else f"White stones captured   {r['captures']}"
        s.label(center,552,change,21,INK,True,396,True)
        s.label(center,590,f"Black area margin   {r['margin']:+g}",21,INK,False,396,True)
        s.label(center,626,"Game over" if not i else "White to play next",19,RUST if not i else GREEN,True,396,True)
    s.rect(32,678,12,22,OCHRE,3)
    s.label(60,696,"The ring marks a legal placement. Both alternatives keep play open. Neither predicts a win.",
            21,INK,True,1346)
    return s.raster()


def write(d,folder):
    """Table, caveats, original archive and reproducible post hoc calculation."""
    from .reports import save

    table = ["| Qwen | W/D/L | Qwen passes | Bot passes | Expected on Qwen turns | Behind | Capture available |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    table.extend("| "+" | ".join(map(str,row))+" |" for row in lines(d))
    links = (f"[Raw match archive]({RAW}) · [Extract](../../../results/checks/{FILE.name}) · "
             "[Methods and checks](../../reviews/50-uniform.md) · [Script](../../../src/go_study/uniform_audit.py)")
    scope = ("Exclude the opening and forced passes. The bot and Qwen generally see different boards. "
             "Expected counts sum one divided by the number of legal actions at each of Qwen’s actual choices, "
             "including pass. This does not predict the number of passes in a new game. Behind uses the area "
             "score at that instant including komi. A capture need not be strategically good. The archived "
             "openings were used in both colors with the same opponent random streams. Turns within games are "
             "dependent. These post hoc checks do not establish how the new language player will perform.")
    trial = d["simulation"]
    hypothetical = "\n".join(["| "+" | ".join(trial["columns"])+" |","|---|---:|---:|---|",
                              *("| "+" | ".join(map(str,row))+" |" for row in trial["rows"])])
    save(folder/"experiment.md","\n\n".join(["# Why could Qwen lose to a uniform random bot?",links,note(d),
         "\n".join(table),scope,"## A known losing pass",story(d),
         "![Actual ending and legal captures](../../../docs/assets/random-pass.png)",check(d),
         "## Would signed search prevent every losing pass?",trial["note"],hypothetical,
         "[Derivation and simulated leaf values](../../reviews/51-pass-decisions.md)",
         "Recompute with `uv run --no-sync go-study uniform-audit --folder PATH_TO_PILOT`."]))
    save(folder/"learnings.md","\n\n".join(["# What the uniform games show",note(d),
         story(d),scope,trial["note"],links]))


def paper(p,d,assets):
    """Report the observed and counterfactual branches with distinct labels."""
    p.page("Earlier protocol   /   Uniform legal opponent")
    p.head("Why could Qwen lose to a random player?",16)
    p.p(note(d),9.2)
    p.table(["Qwen","W/D/L","Qwen pass","Bot pass","Expected","Behind","Capture"],lines(d),
            [.20,.10,.15,.13,.14,.12,.16],17,8)
    p.p("Omit forced passes and fixed opening moves. Expected sums one over the legal action count on each "
        "Qwen turn. Behind and Capture count passes while trailing on area including komi and passes with a "
        "legal capture. Repeated turns are dependent. This is a post hoc diagnostic.",9)
    p.figure(assets/"random-pass.png",724/1440)
    p.p(story(d),9.2)
    p.p(check(d),9)
    p.p(d["simulation"]["note"],9)
    from .az_report import GIT
    from .visuals import GREEN

    p.y += 14
    p.text(p.left,p.y,"Open replay, equations and the original archived choices",9,"Bold",GREEN)
    y = p.height-p.y
    p.c.linkURL(GIT+"/blob/main/reports/reviews/50-uniform.md",(p.left,y-3,p.left+p.w,y+10),thickness=0)
