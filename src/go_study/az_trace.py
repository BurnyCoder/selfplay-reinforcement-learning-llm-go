"""Join the turn-level prediction journal to the final saved games. Publish only validated fields."""
import json
from collections import Counter, defaultdict
from itertools import batched, groupby

import zstandard as zstd

from . import az_depth
from .az_numbers import DigitCodec
from .az_reference import Answers, reconstruct
from .go import replay
from .records import encoded, read_json, read_lines, write_lines
from .registry import LOGS, stable_seed
from .verbal import CFG, NAME, TERMINAL_RUN

TRAIN = "training-search.jsonl.zst"
MATCH = "evaluation-search.jsonl.zst"


def collect_rows(codec,predictions):
    """Deduplicate identical calls within one group while preserving their exact multiplicity."""
    numeric = isinstance(codec,DigitCodec)
    extra = ["digits","digit_tokens","digit_logits"] if numeric else ["wdl"]
    cues = [codec.cue] if numeric else [CFG["move_suffix"],CFG["outcome_suffix"]]
    columns = ["prompts","logits","values","tokens","reasons","stops","legal",*extra]
    fields = ["prompt","logits","value","tokens","reason","stop","legal",*extra]
    indexed = {}
    for e in predictions:
        if e["role"]!="language" or e["cues"]!=cues:
            raise ValueError("Unexpected search actor or prediction format")
        for values in zip(*(e[k] for k in columns),strict=True):
            row = dict(zip(fields,values,strict=True))
            key = row["prompt"],tuple(row["legal"])
            if key not in indexed:
                indexed[key] = [row,0]
            entry = indexed[key]
            if entry[0]!=row:
                raise ValueError("Unequal answers for the same request within one search")
            entry[1] += 1
    return [dict(row,uses=n) for row,n in indexed.values()]


def journal(folder,codec):
    """Keep predictions preceding each committed move. A replay after a restart replaces a suffix."""
    output,pending = {},[]
    panel = None
    pack = zstd.ZstdCompressor(level=1)
    for path in sorted(folder.glob("*.jsonl.zst")):
        with zstd.open(path,"rt",encoding="utf-8") as stream:
            for line in stream:
                # The recorder puts the event type first. Ignore loading, incomplete text and training.
                if not any('"event":"'+k+'"' in line[:100] for k in ("starting","comparison","prediction","move")):
                    continue
                e = json.loads(line)
                if e["event"]=="starting":
                    panel,pending = None,[]
                elif e["event"]=="comparison":
                    panel = e["name"]
                elif e["event"]=="prediction":
                    pending.append(e)
                elif pending:
                    key = (panel or str(e["block"]),e["game"],e["ply"])
                    data = {"key":list(key),"answers":collect_rows(codec,pending)}
                    output[key] = pack.compress(encoded(data).encode("utf-8"))
                    pending = []
    return output


def turns(games,spec,training):
    """Recover the logical turn order without consulting the search engine or neural network."""
    states = [replay(spec.size,g.get("opening",[])) for g in games]
    while any(len(s.moves)<len(g["moves"]) for g,s in zip(games,states,strict=True)):
        for actor in ((True,) if training else (False,True)):
            group = []
            for i,(g,s) in enumerate(zip(games,states,strict=True)):
                n = len(s.moves)
                if n>=len(g["moves"]) or (not training and (s.turn==g["color"])!=actor):
                    continue
                move = g["moves"][n]
                d = g["decisions"][n-len(g.get("opening",[]))]
                states[i] = s.play(move)
                if training:
                    seed = stable_seed(spec.job.seed,spec.job.start,"self-play",g["actor_block"]+1,g["index"],n)
                    game = g["id"]
                elif actor or g["opponent"]=="start":
                    seed = stable_seed(g["match_seed"],"player" if actor else "bot",n)
                    game = str(g["match_seed"])
                else:
                    continue
                group.append((game,s,d,move,seed))
            if group:
                yield group


def schedule(raw,spec,panels):
    """Self-play batches start together. Evaluation records carry an explicit batch number."""
    if panels is None:
        for i in range(1,spec.blocks+1):
            games = read_lines(raw/"blocks"/f"{i:02d}.jsonl.zst")
            for batch in batched(games,spec.parallel):
                for group in turns(batch,spec,True):
                    yield str(i),group
    else:
        for key in panels:
            for _,games in groupby(read_lines(raw/(key+".jsonl.zst")),key=lambda g:g["batch"]):
                for group in turns(list(games),spec,False):
                    yield key,group


def verify_turn(codec,saved,key,group,train,trials):
    """Verify every root and leaf. The index identifies the first game and its actual ply."""
    game,state = group[0][:2]
    if saved["key"]!=[key,game,len(state.moves)+1]:
        raise ValueError("Wrong game or turn in search trace")
    a = Answers(codec,saved["answers"])
    stats = Counter()
    for _,s,d,move,seed in group:
        stats.update(reconstruct(s,d,move,seed,train,trials,a))
    a.done()
    return stats


def audit_search(raw,spec,codec,*,panels=None,rebuild=False):
    """Save a portable record once, then require exact correspondence on every public verification."""
    train = panels is None
    path = raw/(TRAIN if train else MATCH)
    if rebuild and not path.is_file():
        source = journal(LOGS/(spec.job.run_id+("" if train else "-evaluation")),codec)
        def selected():
            shared = train and spec.job.run_id==TERMINAL_RUN
            if shared:
                from . import az_shared

                # Every donor row is still replayed below against the copied game and actual seeds.
                yield from az_shared.first_searches(az_shared.donor(TRAIN))
            for key,group in schedule(raw,spec,panels):
                if shared and key=="1":
                    continue
                game,state = group[0][:2]
                pointer = key,game,len(state.moves)+1
                if pointer not in source:
                    raise ValueError(f"No recorded search for {pointer}")
                yield json.loads(zstd.decompress(source.pop(pointer)))
        write_lines(path,selected())
    rows,seen = defaultdict(Counter),defaultdict(dict)
    prefix = (read_json(az_depth.PREFIX)["prefix"] if train and spec.job.run_id==NAME
              and az_depth.PREFIX.is_file() else [])
    for (key,group),saved in zip(schedule(raw,spec,panels),read_lines(path),strict=True):
        stats = verify_turn(codec,saved,key,group,train,spec.trials)
        if prefix and az_depth.record_group(saved["key"],group,stats)!=prefix.pop(0):
            raise ValueError("A published search changed after restart")
        rows[key].update(stats)
        az_depth.tally(seen[key],group[0][2].get("role","player"),saved["answers"])
    if prefix:
        raise ValueError("Missing searches from the early actor")
    return {k:{**v,**az_depth.response_counts(seen[k])} for k,v in rows.items()}
