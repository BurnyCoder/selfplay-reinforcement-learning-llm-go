"""Download only public evidence and check both raw files and LoRA projections on CPU.

Sources https://huggingface.co/docs/huggingface_hub/en/package_reference/file_download
and https://huggingface.co/docs/safetensors/index . See docs/audit.md for the scope.
"""
from math import isclose
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors import safe_open

from . import audit, az_report
from .records import read_json
from .registry import CACHE, DESIGN, digest
from .training import Workspace
from .verbal import CFG, settings

EXPORTS = ("start","first","final")


def adapters(row,folder):
    """Check all exported bytes, then recompute the effective changes to the Go player."""
    expected = row["reload"]["exports"]
    files = {k:folder/(k+".safetensors") for k in EXPORTS}
    if set(expected)!=set(files) or any(digest(f)!=expected[k] for k,f in files.items()):
        raise ValueError("Adapter digest differs from the frozen result")
    model = row["model"]
    wanted = model["trainable"]
    # LoRA Eq. 3, https://arxiv.org/pdf/2106.09685v2#page=4 . A zero B makes BA zero.
    a = {k for k in wanted if ".lora_A." in k}
    b = {k.replace(".lora_A.",".lora_B.") for k in a}
    with safe_open(files["start"],framework="pt",device="cpu") as initial:
        if (not a or a|b!=set(wanted) or set(wanted)!=set(initial.keys())
                or any(initial.get_tensor(k).count_nonzero().item() for k in b)):
            raise ValueError("Unexpected initial low-rank projection")
    scale = model["training"]["alpha"]/model["training"]["rank"]
    changes = {k:audit.delta(files["start"],files[k],wanted,scale) for k in ("first","final")}
    # Reduction order can vary between CPU libraries. Never round counts or file digests.
    # https://docs.pytorch.org/docs/2.16/notes/numerical_accuracy.html
    expected = row["audit"]["changes"]
    if set(changes)!=set(expected):
        raise ValueError("Missing change measurement")
    for k,out in changes.items():
        if set(out)!=set(expected[k]):
            raise ValueError("Unexpected change group")
        for group,metrics in out.items():
            ref = expected[k][group]
            if set(metrics)!=set(ref) or any(
                    not isclose(v,ref[name],rel_tol=1e-12) if name=="l2" else v!=ref[name]
                    for name,v in metrics.items()):
                raise ValueError("Adapter change differs from the release")
    return {"changes":changes,"initial_zero_modules":len(b)}


def verify(spec):
    """Use public Hub snapshots and the checked-out manifest. Never load the Qwen weights."""
    from .az_run import freeze

    run = spec.job.run_id
    manifest = az_report.result_path(run)
    if not manifest.is_file():
        raise FileNotFoundError(f"No frozen release in this checkout for {run}")
    row = read_json(manifest)
    if az_report.identity(row)!=run or set(row["files"])!=set(az_report.names(row)):
        raise ValueError("Unexpected public run or files")
    # Use the Hub cache without modifying downloaded files. The cache paths end in resolved commits.
    def fetch(repo,patterns,**options):
        return Path(snapshot_download(repo,token=False,cache_dir=CACHE,allow_patterns=patterns,
                                      max_workers=3,**options))
    source = fetch(DESIGN["post"]["id"],["config.json","tokenizer.json","tokenizer_config.json",
                   "chat_template.jinja"],revision=CFG["revision"])
    raw = fetch(DESIGN["hub"],[f"runs/{run}/{k}" for k in row["files"]],repo_type="dataset")
    folder = raw/"runs"/run
    if any(digest(folder/k)!=v for k,v in row["files"].items()):
        raise ValueError("Raw digest differs from the frozen result")
    model = fetch(settings(run)["model"],[f"{run}/{k}.safetensors" for k in EXPORTS])
    info = adapters(row,model/run)
    info.update(dataset=raw.name,model=model.name,tokenizer=source.name,raw_files=len(row["files"]))
    return {**freeze(spec,Workspace(folder,None),verify_only=True),"public":info}
