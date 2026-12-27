"""Fresh development comparisons after the pilot loss. See reports/reviews/17-recovery-matches.md.

Study assignments, the previous exploratory comparison and their raw scores remain separate.
"""
from dataclasses import asdict, dataclass, replace

from .duel_report import compact
from .head_to_head import batches, replay_pair, run_pair
from .records import read_json
from .registry import LOCAL, RESULTS
from .study_lock import RELEASES, development_spec, published
from .training import BATCH

FOLDER = RESULTS/"challenges"


@dataclass(frozen=True)
class Challenge:
    """One released training intervention against the exact weights from before its first update."""
    key: str
    stage: str
    checkpoint: str
    repeat: bool = False

    def __post_init__(self):
        if self.checkpoint not in ("first","final"):
            raise ValueError("An optimization check is not a playing checkpoint")

    @property
    def name(self):
        return "dev-match-"+self.key+("-repeat" if self.repeat else "")

    @property
    def label(self):
        title = {"base":"Base, first block","post-first":"Post, first block","post-final":"Post, final",
                 "post-g":"Post, Gumbel training","base-g":"Base, Gumbel training"}[self.key]
        return title+(" (repeat)" if self.repeat else "")

    @property
    def archive(self):
        return self.name+".jsonl.zst"

    def plan(self,size):
        # Both algorithms and all checkpoint pairs use identical tie streams for a given history and color.
        return batches(size,offset=9 if self.repeat else 5,stream="development-checkpoint-pairs-v1")

    def inputs(self):
        """Check model provenance without opening weights. Recover only the exposed training blocks."""
        from .study_lock import calibration

        choice,_ = calibration(RESULTS)
        original = development_spec(self.stage,*choice)
        job = original.job
        source = read_json(RESULTS/"runs"/f"{job.run_id}.json")
        if (source["config"]!=asdict(original) or not source["reload"]["matched"]
                or source["training"]["run_id"]!=job.run_id or not job.pilot or job.block_one!="pure"):
            raise ValueError("Incompatible checkpoint source")
        weights = {k:source["reload"]["exports"][k] for k in ("start",self.checkpoint)}
        if replace(self,repeat=False) in EXTRA:
            check_start(original,reference(original),weights["start"])
        if weights[self.checkpoint]==weights["start"]:
            raise ValueError("The chosen export is unchanged")
        blocks = source["training"]["blocks"]
        if self.checkpoint=="first":
            blocks = blocks[:1]
        spec = replace(original,job=replace(job,run_id=self.name))
        return spec,weights,blocks,job,self.plan(spec.size),self.checkpoint,self.archive


CASES = (Challenge("base","base-A","final"),Challenge("post-first","main","first"),
         Challenge("post-final","main","final"))
EXTRA = (Challenge("post-g","search-post","final"),Challenge("base-g","search-base","final"))
CANDIDATES = CASES+EXTRA


def reference(spec):
    """Use the original A configuration, including its language revision and development seed."""
    stage = {"post":"main","base":"base-A"}[spec.job.start]
    job = development_spec(stage,spec.size,spec.volume).job
    return read_json(RESULTS/"runs"/(job.run_id+".json"))


def check_start(spec,record,actual):
    """The search change may not alter the decoder, adapter initialization or either Go head."""
    a = development_spec({"post":"main","base":"base-A"}[spec.job.start],spec.size,spec.volume)
    g = development_spec("search-"+spec.job.start,spec.size,spec.volume)
    if (spec!=g or asdict(a)!=record["config"] or not record["reload"]["matched"]
            or actual!=record["reload"]["exports"]["start"] or g.job.seed!=a.job.seed):
        raise ValueError("Gumbel comparison requires the matching A initialization")


def majority(record):
    """Wins count once. A draw can help the score without increasing the number of wins."""
    s = record["scores"]["puct"]
    return s["wins"]*2>s["games"]


def choose_repeat(records):
    """Exactly one trained player can qualify. No replacement after a failed repeat."""
    for case,d in zip(CANDIDATES,records):
        if d["id"]!=case.name:
            raise ValueError("Unexpected checkpoint order")
        if majority(d):
            return replace(case,repeat=True)
    return None


def next_case(records):
    """Finish the three scheduled contrasts even when the first one wins."""
    expected = CASES[0]
    for n,d in enumerate(records,1):
        if expected is None or d["id"]!=expected.name:
            raise ValueError("Out-of-order development result")
        if expected.repeat:
            expected = None
        elif n<len(CASES):
            expected = CASES[n]
        else:
            # Follow the decision before seeing Base scores. No reuse after a failed repeat.
            repeat = choose_repeat(records[:n])
            expected = repeat or (CANDIDATES[n] if n<len(CANDIDATES) else None)
    return expected


def completed(root=FOLDER):
    """Never use an unchecked summary to choose the reserved player or present a result."""
    records = []
    remaining = set(root.glob("*.json"))
    while remaining:
        case = next_case(records)
        if not case or (path:=root/(case.name+".json")) not in remaining:
            raise ValueError("Missing or unexpected head-to-head evidence")
        d = read_json(path)
        spec,weights,blocks,job,plan,checkpoint,archive = case.inputs()
        saved = compact(d,spec,weights,plan=plan,source=job.run_id)
        updates = sum(b["examples"] for b in blocks)//BATCH
        records.append(dict(saved,key=case.key,repeat=case.repeat,checkpoint=checkpoint,label=case.label,
                            archive=archive,blocks=len(blocks),updates=updates))
        remaining.remove(path)
    return records


def require_search_turn(spec):
    """An intervention can train only when it is the next prospective development comparison."""
    case = next_case(completed())
    if (case not in EXTRA or spec!=development_spec(case.stage,spec.size,spec.volume)):
        raise ValueError("This search intervention is out of order or superseded by a repeat")


def play(key):
    """Require the current public revision and a previous verified release of the source model."""
    from .phases import require_release

    case = next_case(completed())
    if not case or key!=case.name.removeprefix("dev-match-"):
        raise ValueError("Choose only the next planned comparison")
    revision = require_release()["github"]
    args = case.inputs()
    if not published(RELEASES,"trained-"+args[3].run_id):
        raise ValueError("Publish training before playing")
    run_pair(revision,FOLDER/(case.name+".json"),*args)


def verify(key,folder):
    """Replay every action and exposure check from the local or signed-out game archive."""
    for row in completed():
        if row["id"]!="dev-match-"+key:
            continue
        case = next(c for c in CANDIDATES if c.key==row["key"])
        args = replace(case,repeat=row["repeat"]).inputs()
        result = replay_pair(folder or LOCAL/row["source"],*args)
        saved = read_json(FOLDER/(row["id"]+".json"))
        if any(saved[k]!=v for k,v in result.items()):
            raise ValueError("Match replay differs from saved record")
        return result["scores"]
    raise ValueError("This checkpoint pair has not been evaluated")
