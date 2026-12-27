"""Original study diagrams and a faithful procedural Go replay. No sampled model runs here.

Draw at fixed point coordinates with https://docs.reportlab.com/reportlab/userguide/ch2_graphics/
and rasterize in memory with https://pymupdf.readthedocs.io/en/latest/page.html#Page.get_pixmap .
"""
import io
from pathlib import Path

import pymupdf
import reportlab
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from .go import COLS, coordinate
from .registry import DESIGN

INK, CREAM, MINT, OCHRE = "#102f31","#faf7ec","#6fe3be","#f0b968"
PAPER, GREEN, RUST, MUTED = "#ffffff","#006e59","#a14124","#536a68"


def fonts():
    """Use embedded Bitstream Vera faces bundled with the locked reportlab build."""
    folder = Path(reportlab.__file__).parent/"fonts"
    for label,file in [("Body","Vera"),("Bold","VeraBd"),("Em","VeraIt")]:
        if label not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(label,str(folder/(file+".ttf"))))


class Sheet:
    """Top-left drawing coordinates keep report, poster and animated frame geometry consistent."""

    def __init__(self,width=1440,height=810,background=CREAM):
        fonts()
        self.io = io.BytesIO()
        self.width,self.height = width,height
        self.c = Canvas(self.io,pagesize=(width,height),invariant=True)
        self.rect(0,0,width,height,background)

    def rect(self,x,y,w,h,tone,r=0):
        self.c.setFillColor(HexColor(tone))
        self.c.roundRect(x,self.height-y-h,w,h,r,fill=1,stroke=0)

    def dot(self,x,y,r,tone):
        self.c.setFillColor(HexColor(tone))
        self.c.circle(x,self.height-y,r,fill=1,stroke=0)

    def line(self,x,y,x2,y2,tone=INK,weight=2):
        self.c.setStrokeColor(HexColor(tone))
        self.c.setLineWidth(weight)
        self.c.line(x,self.height-y,x2,self.height-y2)

    def label(self,x,y,text,pt=22,tone=INK,bold=False,width=None,center=False):
        font = "Bold" if bold else "Body"
        if width:
            pt = min(pt,pt*width/max(1,pdfmetrics.stringWidth(text,font,pt)))
        self.c.setFont(font,pt)
        self.c.setFillColor(HexColor(tone))
        fn = self.c.drawCentredString if center else self.c.drawString
        fn(x,self.height-y,text)

    def arrow(self,x,y,end,tone=GREEN):
        d = 1 if end>x else -1
        self.line(x,y,end,y,tone,4)
        for offset in (-8,8):
            self.line(end,y,end-d*12,y+offset,tone,4)

    def raster(self,scale=1):
        self.c.save()
        with pymupdf.open(stream=self.io.getvalue(),filetype="pdf") as doc:
            pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(scale,scale),alpha=False)
            return Image.frombytes("RGB",(pix.width,pix.height),pix.samples)


def board(s,x,y,side,frame):
    """Render the saved pre-action board with a ring marking the recorded next move."""
    rows = frame["board"]
    n = len(rows)
    step = side/(n+1)
    first, end = step, side-step
    s.rect(x+5,y+7,side,side,"#143834",12)
    s.rect(x,y,side,side,"#edbe7c",12)
    for i in range(n):
        pos = step*(i+1)
        s.line(x+pos,y+first,x+pos,y+end,"#805528",1.3)
        s.line(x+first,y+pos,x+end,y+pos,"#805528",1.3)
        s.label(x+pos,y+side-step*.18,COLS[i],step*.32,"#63401b",True,center=True)
        s.label(x+step*.28,y+pos+step*.11,str(n-i),step*.32,"#63401b",True,center=True)
    for j,row in enumerate(rows):
        for i,point in enumerate(row):
            a = (n-1-j)*n+i
            px,py = x+(i+1)*step, y+(j+1)*step
            if (i,j) in ((2,2),(2,n-3),(n-3,2),(n-3,n-3),(n//2,n//2)):
                s.dot(px,py,step*.08,"#5e3b1a")
            if point!=".":
                s.dot(px+1,py+step*.06,step*.445,"#866443")
                s.dot(px,py,step*.445,"#132022" if point=="X" else "#fffdf3")
                s.dot(px-step*.14,py-step*.16,step*.105,"#3d4c4e" if point=="X" else "#ffffff")
            if frame.get("move")==a:
                s.dot(px,py,step*.33,"#00614f")
                s.dot(px,py,step*.205,MINT)


def distribution(s,x,y,width,frame,n,pt=20):
    """Every bar has the same 0 to 100 percent axis. Show only nonzero visit shares."""
    visits = frame.get("visits")
    if not visits:
        s.label(x,y,"Two passes. The referee scores the board." if frame["action"]=="End"
                else "Expert target in this position.",pt,CREAM,width=width)
        return
    total = sum(visits)
    for i,a in enumerate(sorted(range(len(visits)),key=lambda a:-visits[a])[:4]):
        if not visits[a]:
            continue
        top = y+pt*1.65*i
        s.label(x,top,coordinate(n,a),pt,CREAM,True)
        s.rect(x+pt*3,top-pt*.7,width-pt*7,pt*.6,"#345551",3)
        s.rect(x+pt*3,top-pt*.7,(width-pt*7)*visits[a]/total,pt*.6,MINT,3)
        s.label(x+width-pt*3.4,top,f"{visits[a]}/{total}",pt,CREAM)


def replay_figure(data,folder,filename="game.gif"):
    """Keep terminal frames and identical boards with different pass states distinct."""
    game = data["example"]
    images = []
    for i,frame in enumerate(game["states"]):
        s = Sheet(960,452,INK)
        board(s,22,22,402,frame)
        s.label(462,58,game["label"].upper(),17,MINT,True,460)
        s.label(462,111,f"After {i} of {len(game['moves'])} moves",32,CREAM,True,465)
        caption = ("Black" if frame["turn"]==1 else "White")+" plays "+frame["action"]
        if frame["action"]=="End":
            caption = f"Final margin for Black {game['margin']:+d}"
        s.label(462,155,caption,28,OCHRE,True,455)
        s.label(462,215,"ROOT VISITS    /    TOP MOVES",16,MINT,True)
        distribution(s,462,255,453,frame,game["size"])
        s.label(462,409,"Green ring = next move. Each bar starts at zero.",17,CREAM,width=460)
        images.append(s.raster())
    images[0].save(folder/filename,save_all=True,append_images=images[1:],loop=0,
                   duration=[max(260,min(1150,26000//len(images)))]*(len(images)-1)+[2200],disposal=2)


def flow():
    """Show the training feedback path separately from matched assessment."""
    s = Sheet(1440,748)
    s.label(52,69,"How the next player learns",43,INK,True)
    s.label(54,111,"In pure self-play, Qwen supplies both players. The referee supplies legal moves and the result.",23,MUTED)
    nodes = [(52,162,"01","Go referee",["Board, turn, komi","Full legal mask"]),
             (398,162,"02","Qwen text model",["LoRA + Go heads","Policy and value"]),
             (744,162,"03","Tree search",[f"{DESIGN['search']['simulations']} simulations",
                                        "Choose and play"]),
             (1090,162,"04","Finish games",["Two passes","Area score"]),
             (1090,382,"05","Build targets",["Root visit fractions","Signed final reward"]),
             (744,382,"06","Fit the player",["Policy cross-entropy","Value squared error"]),
             (398,382,"07","New weights",["Update once per batch","Play a fresh block"])]
    for x,y,num,title,lines in nodes:
        s.rect(x,y,297,155,INK if int(num)<5 else GREEN,12)
        s.label(x+18,y+37,num,20,MINT,True)
        s.label(x+63,y+38,title,23,CREAM,True,220)
        for j,t in enumerate(lines):
            s.label(x+19,y+91+32*j,t,20,CREAM,width=260)
    for x in (350,696,1042):
        s.arrow(x+4,239,x+40)
    for x in (696,1042):
        s.arrow(x+40,460,x+4)
    for x,top,direction in ((1238,323,1),(546,376,-1)):
        bottom = top+direction*50
        s.line(x,top,x,bottom,GREEN,4)
        for dx in (-8,8):
            s.line(x,bottom,x+dx,bottom-direction*12,GREEN,4)
    s.label(54,423,"REPEAT",18,RUST,True)
    s.label(54,467,f"{DESIGN['training']['blocks']} training blocks",23,INK,True)
    s.label(54,506,"No expert in A or B",22,INK)
    s.rect(52,592,1335,109,"#dfebe2",12)
    s.label(77,637,"Frozen start + finish",23,INK,True)
    s.label(77,672,"No parameter updates",19,MUTED)
    s.arrow(395,647,457)
    s.label(492,637,"Search enabled first",23,INK,True)
    s.label(492,672,"Same openings and colors",19,MUTED)
    s.arrow(867,647,930)
    s.label(960,637,"Direct play second",23,INK,True)
    s.label(960,672,"Base A is the primary test",19,MUTED)
    return s.raster()


def brief(data,poster):
    """Use a real frame and the measured counts, including the no-results state."""
    h = 2050 if poster else 810
    s = Sheet(1440,h,INK)
    game = data["example"]
    example = game["states"][max(0,len(game["states"])//2-1)]
    s.label(61,62,"HYPERCURIOUS LAB     /     REINFORCEMENT LEARNING                                  GO   ×   QWEN",21,MINT,True,1300)
    s.line(60,92,1380,92,"#61837c")
    s.label(60,187,"Can Qwen learn Go",74,CREAM,True,753)
    s.label(60,273,"by playing itself?",74,CREAM,True,753)
    s.label(64,348,"Qwen plays AlphaZero’s network role.",31,MINT,True,730)
    s.label(64,399,"A reason comes before policy and value tokens.",26,CREAM,width=730)
    s.label(64,438,"MCTS plays one move. Both sides search.",26,CREAM,width=730)
    s.label(64,477,"LoRA learns from visits and the final outcome.",26,CREAM,width=730)
    board(s,876,133,487,example)
    s.label(1120,666,game["label"]+"   /   next move "+example["action"],19,OCHRE,True,520,True)
    s.label(64,563,"TEST   /   SAME OPENINGS, BOTH COLORS",18,OCHRE,True)
    s.label(64,613,"Can it beat its own starting weights?",29,CREAM,True,width=745)
    s.label(64,655,"Check a majority again on fresh openings.",24,CREAM,width=755)
    c = data["counts"]
    s.rect(0,723,1440,87,MINT)
    s.label(60,779,f"{c['evaluated']} of {c['jobs']} original runs evaluated",29,INK,True)
    verdict = data["assessment"]["decisions"]["base-A"]["verdict"]
    s.label(824,779,"Original Base test   /   "+verdict,28,INK,True,555)
    if poster:
        s.rect(0,810,1440,h-810,CREAM)
        s.label(60,888,"A   /   ORIGINAL COMPARISONS",24,GREEN,True)
        rows = [("Initialization","Post-trained Qwen, Base Qwen or random weights"),
                ("Policy","A Go head or one tied vocabulary row per move"),
                ("Learning","Adapters and heads, heads alone or full text updates"),
                ("Search","Standard PUCT or Gumbel AlphaZero at equal budget"),
                ("Experience","Self-play, first-block relabeling or expert imitation")]
        for i,(name,answer) in enumerate(rows):
            y = 954+69*i
            s.label(60,y,name,28,INK,True)
            s.label(440,y,answer,26,INK,width=930)
            s.line(60,y+22,1378,y+22,"#bdd3c8")
        s.label(60,1340,"B   /   EARLIER PREREGISTERED BASE TEST",24,GREEN,True)
        for j,(title,lines) in enumerate([
            ("Compare",["Tactical and UCT bots","Both colors per opening","Win 1, draw ½, loss 0"]),
            ("Subtract",["Final minus initial","Direct score for Base A",f"At least {data['threshold']} percentage points"]),
            ("Replicate",["One outcome per seed",f"{len(DESIGN['seeds'])} independent Base A runs","One exact binomial test"])]):
            x = 60+j*450
            s.rect(x,1382,416,239,"#e0ede4",14)
            s.label(x+22,1444,title,31,INK,True)
            for k,t in enumerate(lines):
                s.label(x+22,1498+41*k,t,22,INK,width=374)
        s.label(60,1702,"C   /   EVIDENCE AND LIMITS",24,GREEN,True)
        if c["evaluated"]:
            decision = data["assessment"]["decisions"]["base-A"]
            message = f"Base A successes so far    {decision['successes']} of {decision['observed']} observed."
        else:
            message = "Study scores are pending. The example is separate from the study."
        s.label(60,1765,message,29,INK,True,width=1300)
        s.label(60,1817,"Performance depends on the rules engine, board, search budget and opponent set.",25,INK)
        s.label(60,1860,"Unknown Go exposure in pretraining limits what a transfer advantage could establish.",25,INK,width=1310)
        s.line(60,1918,1378,1918,"#9ab8ab")
        s.label(60,1970,'Libor “Burny” Burian    /    Hypercurious Lab    /    burian.lib@gmail.com',23,INK,True)
        s.label(60,2014,"burnycoder.github.io/selfplay-reinforcement-learning-llm-go/     ·     Protocol, records and sources",21,GREEN)
    return s.raster(1.5 if poster else 1)


def figures(data,folder):
    folder.mkdir(parents=True,exist_ok=True)
    from . import az_plots
    from .verbal import diagram

    diagram().save(folder/"language-az.png")
    if item:=data.get("uniform_audit"):
        from .uniform_report import figure as uniform_figure

        uniform_figure(item).save(folder/"random-pass.png")
    for key in ("az","terminal","numbers"):
        if first:=data.get(key+"_first"):
            if not data.get(key):
                az_plots.chart(az_plots.training(first)).save(folder/f"training-{first['training']['run_id']}.png")
            if first["case"]:
                az_plots.positions(first,starting=True).save(folder/f"first-{first['training']['run_id']}.png")
        if r:=data.get(key):
            az_plots.save(r,folder)
    if opening:=data.get("language_opening"):
        from .az_opening import figure

        figure(opening).save(folder/"first-language.png")
    if early:=data.get("early_passes"):
        from .az_early import figure as pass_plot

        pass_plot(early["games"]).save(folder/"early-passes.png")
    if late:=data.get("late_passes"):
        from . import az_late

        az_late.figure(late).save(folder/"late-passes.png")
    flow().save(folder/"architecture.png")
    brief(data,False).save(folder/"share.png")
    brief(data,True).save(folder/"poster.png")
    from . import readme_figures

    readme_figures.draw(data,folder)
    replay_figure(data,folder)
    if data.get("values"):
        from .value_report import figure as value_plot

        value_plot(data["values"]).save(folder/"values.png")
    if data.get("draws"):
        from .draw_scores import examples
        from .draw_scores import figure as draw_plot
        from .draw_video import export

        draw_plot(data["draws"]).save(folder/"draws.png")
        if game := examples(data["draws"]["blocks"]).get("both"):
            export(game,folder)
    if data.get("recovery"):
        from .recovery import plot

        plot(data["recovery"]).save(folder/"recovery.png")
    if d:=data.get("decisions"):
        from .decision_report import figure as decisions

        decisions(d["rows"]).save(folder/"decisions.png")
    if data.get("duel"):
        from .duel_report import figure as head_to_head

        head_to_head(data["duel"]).save(folder/"head-to-head.png")
        for r in data.get("challenges",[]):
            head_to_head(r).save(folder/(r["id"]+".png"))
    if data.get("fit"):
        from .fit_report import figure

        figure(data["fit"]).save(folder/"fit.png")
    if data["runs"]:
        from .diagnostics import gallery
        from .search_report import chart as search_chart

        gallery(data["runs"],folder)
        if "pilot_example" in data:
            replay_figure({"example":data["pilot_example"]},folder,"game-pilot.gif")
        for r in data["runs"]:
            if r.get("paired"):
                from .match_report import figure as paired_figure

                paired_figure(r).save(folder/f"match-{r['id']}.png")
            if r.get("search_diagnostics",{}).get("early"):
                search_chart(r["search_diagnostics"]).save(folder/f"search-{r['id']}.png")
