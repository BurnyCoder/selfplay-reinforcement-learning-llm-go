"""Independent, public move recommendations from the released decoder and saved adapters.

The Go heads never generated prose. The questions below exclude all later moves.
See reports/reviews/27-language-probe.md for the fixed, outcome-selected sample.
"""
import re

from . import decision_examples
from .captures import describe
from .encoding import snapshot
from .first_moves import FOLDER
from .go import COLS, KOMI, action, coordinate, replay
from .head_to_head import NAME
from .records import Journal, now, read_json, write_json
from .registry import LOGS, RESULTS, digest
from .value_check import PILOT

FILE = RESULTS/"checks"/"language.json"
STAGES = ("start","first","final")
LIMIT = 128
NAME_TEXT = "dev-language-probe-post-A-02"


def cases():
    """The original two decisions plus the original match's largest passed-up capture in a loss."""
    from .duel_report import compact
    from .head_to_head import RESULT, source

    raw = read_json(decision_examples.FILE)
    rows = []
    for g,d in zip(raw["examples"],decision_examples.check(raw),strict=True):
        state = replay(g["size"],g["moves"][:g["ply"]])
        rows.append({"state":state,"played":d["played"],"active":"first","actual":d["actual"]})
    spec,weights,_ = source()
    pair = compact(read_json(RESULT),spec,weights)
    roots = read_json(FOLDER/(NAME+".json"))
    if roots["sha256"]!=pair["sha256"] or roots["id"]!=NAME:
        raise ValueError("Wrong language example source")
    r = describe(pair,roots["captures"])["examples"]["loss"]
    game = pair["games"][r["game"]]
    state = replay(pair["size"],game["moves"][:r["ply"]-1])
    rows.append({"state":state,"played":r["played"]["name"],"active":"final","actual":r["margin"]})
    return rows


def board_text(s):
    """Use a north-up labeled board. GTP skips I. Include a pass in the short history."""
    side = "Black" if s.turn==1 else "White"
    last = coordinate(s.size,s.moves[-1]) if s.moves else "none"
    rows = [f"{s.size-j} "+" ".join(r) for j,r in enumerate(s.rows)]
    return (f"{s.size}x{s.size} Go. X is Black, O is White, . is empty. You play {side}. "
            f"Last move: {last}. White gets {KOMI[s.size]} "
            "extra points. Two consecutive passes end the game.\n  "+" ".join(COLS[:s.size])+"\n"+"\n".join(rows))


def instruction(s):
    """Supply legal actions but never the score, search results or selected action."""
    legal = " ".join(coordinate(s.size,a) for a in s.placements)
    return (board_text(s)+"\nArea scoring counts stones and surrounded empty points.\nLegal moves: "+
            legal+"\nRecommend exactly one move from this list. Give one short English sentence "
            "explaining why it helps on this board. Use exactly two lines:\nMove: <coordinate or pass>\nReason: <sentence>")


def parse(text):
    """Do not search a paragraph for an accidentally legal substring."""
    m = re.fullmatch(r"Move:[ \t]*(pass|[A-HJ][1-9])[ \t]*\r?\nReason:[ \t]*(\S[^\r\n]*)",
                     text.strip(),re.IGNORECASE)
    if not m:
        return None,None
    return ("pass" if m[1].lower()=="pass" else m[1].upper()),m[2].strip()


def analyze(case,text):
    """Check only the action. The statements made in the reason need separate review."""
    s = case["state"]
    move,_ = parse(text)
    legal = {coordinate(s.size,i) for i in s.placements}
    result = {"move":move,"legal":move in legal,"same":move==case["played"],"taken":None,"wins_now":False}
    if result["legal"]:
        after = s.play(action(s.size,move))
        enemy = int(s.turn==1)
        result["taken"] = s.stones[enemy].bit_count()-after.stones[enemy].bit_count()
        result["wins_now"] = after.done and after.winner==s.turn
    return result


def verify(data):
    """Reconstruct the prompts, expected export identities, and referee labels without inference."""
    run = read_json(RESULTS/"runs"/f"{PILOT.run_id}.json")
    boards = cases()
    if data["source"]!=PILOT.run_id or data["limit"]!=LIMIT:
        raise ValueError("Unexpected language test")
    expected = ((stage,i,b) for stage in STAGES for i,b in enumerate(boards))
    for (stage,i,b),row in zip(expected,data["rows"],strict=True):
        tokens = row["token_ids"]
        if (row["stage"]!=stage or row["case"]!=i or not 1<=len(tokens)<=LIMIT
                or row["export"]!=run["reload"]["exports"][stage]
                or row["question"]!=instruction(b["state"]) or row["check"]!=analyze(b,row["answer"])
                or row["stop"] not in ("eos","limit") or (row["stop"]=="limit" and len(tokens)!=LIMIT)):
            raise ValueError("Different checkpoint, question, answer or action check")
    return boards


def vocabulary_model(player):
    """Reuse the actual LoRA-injected decoder, with the original tied LM projection.

    See the Qwen3_5ForCausalLM constructor and _tied_weights_keys at
    https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py
    """
    import torch
    from transformers import Qwen3_5ForCausalLM

    if not player.text.config.tie_word_embeddings:
        raise ValueError("This player requires a tied language head")
    # Allocate only a shell. Replace both modules before moving a single token through it.
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(player.text.config)
    model.model = player.text
    model.lm_head.weight = player.text.embed_tokens.weight
    if any(p.is_meta for p in model.parameters()):
        raise RuntimeError("Missing language model tensors")
    return model.eval()


def chat_tokenizer():
    """Read the exact post-trained snapshot. No downloads or checkpoint code."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(_tokenizer_folder(),trust_remote_code=False,local_files_only=True)


def chat(tok,question):
    """Request only a public answer. The pinned template closes the empty thinking section."""
    return tok.apply_chat_template([{"role":"user","content":question}],enable_thinking=False,
                                   add_generation_prompt=True,tokenize=False)


def answer(model,tok,question,log):
    """Standard greedy decoding. Retain the exact generated token IDs, including the stop."""
    import torch

    prompt = chat(tok,question)
    ids = tok.encode(prompt,add_special_tokens=False)
    x = torch.tensor([ids],device=model.device)
    log.emit("question",prompt=prompt,token_ids=ids)
    with torch.inference_mode():
        generated = model.generate(x,attention_mask=torch.ones_like(x),use_cache=True,do_sample=False,
                                   max_new_tokens=LIMIT,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
    tokens = generated[0,len(ids):].tolist()
    stop = "eos" if tokens[-1]==tok.eos_token_id else "limit"
    raw = tokens[:-1] if stop=="eos" else tokens
    text = tok.decode(raw,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    log.emit("answer",text=text,token_ids=tokens,stop=stop)
    return {"answer":text,"token_ids":tokens,"stop":stop,"question":question,"prompt":prompt}


def generate():
    """Use an isolated journal to leave self-play or evaluation telemetry undisturbed."""
    from .model import Player
    from .phases import require_release
    from .training import Workspace

    if FILE.exists():
        raise FileExistsError("Language answers already exist. Run without --generate to check them.")
    release = require_release("evaluated-"+PILOT.run_id)
    run = read_json(RESULTS/"runs"/f"{PILOT.run_id}.json")
    boards = cases()
    data = {"source":PILOT.run_id,"limit":LIMIT,"revision":release["github"],"rows":[],"started":now()}
    with Journal(NAME_TEXT,root=LOGS/"language") as log:
        player = Player(PILOT,run["config"]["size"],log)
        tok = chat_tokenizer()
        model = vocabulary_model(player)
        for stage in STAGES:
            path = Workspace.for_job(PILOT).weights(stage)
            if (sha:=digest(path))!=run["reload"]["exports"][stage]:
                raise ValueError("Wrong adapter export")
            player.reload(path)
            log.emit("loading",stage=stage,export=sha)
            for i,b in enumerate(boards):
                r = answer(model,tok,instruction(b["state"]),log)
                data["rows"].append({**r,"stage":stage,"case":i,"export":sha,"at":now(),
                                     "check":analyze(b,r["answer"])})
        data.update(resources=log.meter.sample(),completed=now())
        verify(data)
        write_json(FILE,data)
        log.emit("complete",answers=len(data["rows"]))
    return len(data["rows"])


def check_tokens():
    """Verify both the chat serialization and detokenization from the local pinned vocabulary."""
    data = read_json(FILE)
    verify(data)
    tok = chat_tokenizer()
    for r in data["rows"]:
        tokens = r["token_ids"]
        eos = tokens[-1]==tok.eos_token_id
        text = tok.decode(tokens[:-1] if eos else tokens,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        if text!=r["answer"] or chat(tok,r["question"])!=r["prompt"] or eos!=(r["stop"]=="eos"):
            raise ValueError("Answer text or chat template differs")
    return len(data["rows"])


def _tokenizer_folder():
    """Catch missing local inputs before Transformers interprets a path as a Hub ID."""
    folder = snapshot("post")
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        if not (folder / name).is_file():
            raise FileNotFoundError(f"Missing {name}. Run uv run --no-sync go-study fetch --tokenizers-only")
    return folder
