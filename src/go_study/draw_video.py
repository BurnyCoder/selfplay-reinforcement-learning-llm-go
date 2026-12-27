"""Render the first draw decided by stones and komi alone from the audited moves. No new model decisions are made."""
import subprocess

from .draw_scores import components
from .go import KOMI, State, coordinate
from .records import atomic
from .visuals import CREAM, GREEN, INK, MINT, OCHRE, PAPER, Sheet, board

FPS = 2


def positions(ex):
    """The two concluding passes are two different turns, even though no stones change."""
    score = components(ex|{"winner":0})
    if any(ex[k]!=v for k,v in score.items()) or any(score["removed"]+score["empty"]):
        raise ValueError("This replay needs a verified draw with no removals or awarded empty points")
    s = State(ex["size"])
    passes = [0,0]
    yield s,tuple(passes)
    for i,move in enumerate(ex["moves"]):
        passes[i%2] += move==s.pass_move
        s = s.play(move)
        yield s,tuple(passes)


def transcript(ex):
    """Describe the visual counts alongside the ordered moves for readers who skip the clip.
    https://www.w3.org/WAI/media/av/planning/
    """
    black,white = ex["placed"]
    bp,wp = ex["passes"]
    def frequency(n):
        return "once" if n==1 else f"{n} times"

    return (f"The [silent video](../../docs/assets/draw.webm) shows `{ex['id']}`. "
            f"The marker follows the latest placement. Black places {black} stones and passes "
            f"{frequency(bp)}. White places {white} stones and passes {frequency(wp)}. "
            "No stones leave the board. The last two turns are passes. "
            f"All {ex['unclaimed']} empty points are neutral. White receives {KOMI[ex['size']]} points "
            f"of komi, so both sides finish on {black} and each receives reward zero.")


def duration(state):
    """Give passes, the opening explanation and the final score extra time in video frames."""
    if not state.moves or state.done:
        return FPS*(6 if state.done else 4)
    return 3 if state.moves[-1]==state.pass_move else 1


def picture(ex,s,passes):
    """Use the same coordinate system as the paper. Count stones without scoring unfinished play."""
    page = Sheet(1280,720,INK)
    k,n = len(s.moves),s.size
    last = s.moves[-1] if k else None
    who = "Black" if k%2 else "White"
    stones = [v.bit_count() for v in s.stones]
    board(page,35,37,600,{"board":s.rows,"move":last})
    page.label(680,67,f"QWEN   /   SELF-PLAY     •     {n} × {n}     •     {ex['id'].split('/',1)[1]}",21,MINT,True,560)
    title = f"A draw in {len(ex['moves'])} turns"
    detail = f"Black starts. White gets {KOMI[n]} points of komi."
    if k:
        title = f"{who} passes" if last==s.pass_move else f"{who} plays {coordinate(n,last)}"
        detail = "A pass uses a turn and adds no stone." if last==s.pass_move else "The green circle marks the last stone."
    if s.done:
        detail = "Two passes in a row end the game."
    page.label(678,152,title,49,PAPER,True,560)
    page.label(680,201,detail,26,CREAM,False,560)
    page.rect(678,239,564,224,"#1b4545",14)
    for x,label in [(993,"Black"),(1157,"White")]:
        page.label(x,287,label,25,MINT,True,center=True)
    for y,name,counts in [(351,"Stones",stones),(421,"Passes",passes)]:
        page.label(709,y,name,28,CREAM,True)
        for x,v in zip((993,1157),counts,strict=True):
            page.label(x,y,str(v),42,PAPER,True,center=True)
    if s.done:
        note = f"{ex['unclaimed']} empty points score for neither side."
        result = f"Draw    {stones[0]} = {stones[1]} + {KOMI[n]}"
        reason = "Both sides receive a reward of zero."
    else:
        note = "No stones are removed in this game."
        result = f"Turn {k} of {len(ex['moves'])}"
        reason = "After two passes, count the final board."
    page.label(680,518,note,26,CREAM,False,562)
    page.label(678,587,result,44,OCHRE,True,560)
    page.label(680,634,reason,25,CREAM,False,560)
    page.rect(37,665,1204,6,GREEN)
    if k:
        page.rect(37,665,1204*k/len(ex["moves"]),6,MINT)
    return page.raster()


def export(ex,folder):
    """Pipe the original RGB frames to FFmpeg without recording the desktop or a live journal.
    https://ffmpeg.org/ffmpeg-formats.html#rawvideo and https://ffmpeg.org/ffmpeg-codecs.html#libvpx
    """
    args = ["ffmpeg","-v","error","-y","-f","rawvideo","-pixel_format","rgb24","-video_size","1280x720",
            "-framerate",str(FPS),"-i","pipe:0","-an","-c:v","libvpx-vp9","-b:v","0","-crf","20",
            "-cpu-used","4","-threads","1","-pix_fmt","yuv420p","-fflags","+bitexact","-f","webm"]
    with atomic(folder/"draw.webm") as tmp:
        with subprocess.Popen([*args,str(tmp)],stdin=subprocess.PIPE) as encoder:
            for state,passes in positions(ex):
                frame = picture(ex,state,passes)
                data = frame.tobytes()
                for _ in range(duration(state)):
                    encoder.stdin.write(data)
        if encoder.returncode:
            raise subprocess.CalledProcessError(encoder.returncode,args)
    frame.save(folder/"draw-cover.png")
