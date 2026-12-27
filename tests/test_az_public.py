"""Exercise an anonymous release with real CPU tensors and a small Hub stand-in."""
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from go_study import audit, az_public, az_report, az_run
from go_study.az_model import specification
from go_study.records import write_json
from go_study.registry import DESIGN, digest
from go_study.verbal import CFG, DIGIT_RUN, NAME, settings


def fixture(tmp_path,run,*,random_start=False):
    """The first and final adapters modify the same projection, by different amounts."""
    raw,weights = tmp_path/"data"/"runs"/run,tmp_path/"weights"/run
    weights.mkdir(parents=True)
    job = {"run_id":run}
    a = "text.layer.lora_A.default.weight"
    b = a.replace(".lora_A.",".lora_B.")
    wanted = {a:2,b:2}
    files,changes = {},{}
    for i,name in enumerate(("start","first","final")):
        path = weights/(name+".safetensors")
        value = float(i)+.5*random_start
        save_file({a:torch.ones((1,2)),b:torch.full((2,1),value)},path)
        files[name] = digest(path)
        if i:
            changes[name] = audit.delta(weights/"start.safetensors",path,wanted,2)
    row = {"config":{"job":job},"training":{"run_id":run},"audit":{"changes":changes},
           "reload":{"exports":files},"tree_replay":{},"files":{},
           "model":{"trainable":wanted,"training":{"alpha":2,"rank":1}}}
    for k in az_report.names(row):
        f = raw/k
        f.parent.mkdir(parents=True,exist_ok=True)
        f.write_bytes(b"fixture")
        row["files"][k] = digest(f)
    return row,raw,weights


@pytest.mark.parametrize("run",[NAME,DIGIT_RUN])
def test_anonymous_verification_only_fetches_evidence_not_the_decoder(tmp_path,monkeypatch,run):
    r,raw,weights = fixture(tmp_path,run)
    monkeypatch.setattr(az_report,"RESULTS",tmp_path)
    write_json(az_report.result_path(run),r)
    fetch = []
    def download(repo_id,*,token,allow_patterns,**kw):
        assert token is False
        fetch.append(repo_id)
        if repo_id==DESIGN["post"]["id"]:
            assert kw["revision"]==CFG["revision"]
            assert "chat_template.jinja" in allow_patterns and "tokenizer.json" in allow_patterns
            assert not any("safetensors" in p for p in allow_patterns)
            return tmp_path/"tokenizer"
        if repo_id==DESIGN["hub"]:
            assert kw["repo_type"]=="dataset"
            assert set(allow_patterns)=={f"runs/{run}/{k}" for k in r["files"]}
            return raw.parents[1]
        assert repo_id==settings(run)["model"]
        assert set(allow_patterns)=={f"{run}/{name}.safetensors" for name in r["reload"]["exports"]}
        return weights.parent
    def check(spec,space,*,verify_only):
        assert spec==specification(run) and verify_only
        assert space.raw==raw and space.work is None
        return {"run":run}
    monkeypatch.setattr(az_public,"snapshot_download",download)
    monkeypatch.setattr(az_run,"freeze",check)
    result = az_run.dispatch("verify",public=True,digits=run==DIGIT_RUN)
    assert len(fetch)==3 and result["run"]==run
    assert result["public"]["initial_zero_modules"]==1
    assert result["public"]["changes"]["final"]["adapters"]["l2"]==8.
    (raw/"training.json").write_bytes(b"changed")
    with pytest.raises(ValueError,match="digest"):
        az_run.dispatch("verify",public=True,digits=run==DIGIT_RUN)
    assert Path(raw/"training.json").read_bytes()==b"changed"


def test_reject_weight_substitution_changed_statistics_and_nonzero_start(tmp_path):
    r,_,weights = fixture(tmp_path,NAME)
    r["audit"]["changes"]["first"]["adapters"]["l2"] += 1.e-14
    assert az_public.adapters(r,weights)["initial_zero_modules"]==1
    r["audit"]["changes"]["first"]["adapters"]["changed"] = 0
    with pytest.raises(ValueError,match="change"):
        az_public.adapters(r,weights)
    (weights/"final.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError,match="digest"):
        az_public.adapters(r,weights)
    bad,_,folder = fixture(tmp_path,DIGIT_RUN,random_start=True)
    with pytest.raises(ValueError,match="initial"):
        az_public.adapters(bad,folder)


def test_verification_does_not_run_models_or_publish(tmp_path,monkeypatch):
    monkeypatch.setattr(az_report,"RESULTS",tmp_path)
    monkeypatch.setattr(az_public,"snapshot_download",lambda *a,**k:pytest.fail("Unexpected network call"))
    for stage in ("train","resume","freeze","evaluate"):
        with pytest.raises(ValueError,match="verify"):
            az_run.dispatch(stage,public=True)
    with pytest.raises(ValueError,match="folder"):
        az_run.dispatch("verify",tmp_path,public=True)
    with pytest.raises(FileNotFoundError,match="release"):
        az_run.dispatch("verify",public=True)
