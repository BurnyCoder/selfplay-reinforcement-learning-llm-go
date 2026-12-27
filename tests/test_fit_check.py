"""Check the fixed-batch decision on controlled labels. No original player or GPU."""
from copy import deepcopy

import numpy as np
import pytest

from go_study.fit_check import STEPS, assess, balanced, summarize


def rows():
    return [{"id":f"test/g{i}/{i%2}","prompt":f"position {i}",
             "legal":[True,False,True],"target":[.5,0,.5],"outcome":1 if i<2 else -1}
            for i in range(4)]


def prediction():
    return {"logits":[[0.,1000.,0.]]*4,"values":[1,1,-1,-1]}


def test_permutation_and_color_balance_with_distinct_observations():
    a,b,c,d = rows()
    draw = {**b,"outcome":0}
    forced = {**d,"legal":[False,False,True]}
    duplicate = {**b,"prompt":a["prompt"]}
    source = [draw,forced,c,a,duplicate,d,b]
    assert balanced(source)==[c,a,d,b]
    with pytest.raises(ValueError):
        balanced(source[:-1])


def test_nonzero_entropy_and_masked_logits():
    scores = assess(rows(),prediction())
    assert scores["policy"]==pytest.approx(np.log(2))
    assert scores["kl"]==pytest.approx(0,abs=1e-14)
    assert scores["max_value_error"]==0 and scores["value_mse"]==0
    assert scores["action"]==[0]*4
    a = rows()
    a[0]["target"] = [0.,1.,0.]
    with pytest.raises(ValueError):
        assess(a,prediction())
    invalid = prediction()
    invalid["values"][0] = np.nan
    with pytest.raises(ValueError):
        assess(rows(),invalid)


def trace():
    fit = prediction()
    metrics = {"policy_grad":.5,"value_grad":1.,"value_mse":0.,"policy":np.log(2),"loss":np.log(2)}
    return [{"step":i+1,**fit,"metrics":metrics.copy()} for i in range(STEPS)]


def test_only_the_fixed_endpoint_can_pass_and_every_position_must_fit():
    start = trace()
    result = summarize(rows(),start,prediction())
    assert result["pass"] and result["uniform"]["value_mse"]==1
    assert result["reference"]["kl"]==pytest.approx(0,abs=1e-12)
    last = prediction()
    last["values"][0] = .74
    assert not summarize(rows(),start,last)["pass"]  # Mean value error would be small.
    last = prediction()
    last["logits"][0] = [1.,0.,0.]
    assert not summarize(rows(),start,last)["pass"]  # Mean KL would pass.
    no_gradient = deepcopy(start)
    no_gradient[0]["metrics"]["policy_grad"] = 0.
    assert not summarize(rows(),no_gradient,prediction())["pass"]
    for damaged in (start[:-1],start[::-1]):
        with pytest.raises(ValueError):
            summarize(rows(),damaged,prediction())
    start[-2]["metrics"]["policy"] = 0.
    with pytest.raises(ValueError):
        summarize(rows(),start,prediction())


def test_diagnostic_can_pause_without_repeating_an_update(tmp_path):
    """Use a counter to exercise checkpoint control flow, never a pretrained or synthetic player."""
    from go_study.fit_run import learn
    from go_study.records import Journal, Snapshots, read_json, request_pause

    root = tmp_path/"logs"
    settings = {"job":{"run_id":"fixed"}}
    save = Snapshots(tmp_path/"checkpoints","test")
    expected = trace()

    class Counter:
        count = 0

        def state_dict(self):
            return {"step":self.count}

        def load_state_dict(self, entry):
            assert entry["step"]==self.count

        def weights(self):
            return self.state_dict()

        def restore(self, saved):
            self.count = saved["step"]

        def optimizer(self):
            return self

        def update(self, examples, optimizer, micro):
            assert micro==len(examples)==4 and optimizer is self
            log.emit("train_batch",prompts=[r["prompt"] for r in examples],
                     examples=[r["id"] for r in examples],**prediction())
            self.count += 1
            if self.count==2:
                request_pause("fixed",root)
            return expected[self.count-1]["metrics"]

    with Journal("fixed",root) as log:
        log.emit("starting",phase="fit",settings=settings)
        learn(Counter(),rows(),log,save)
        pytest.fail("The pause boundary was missed")
    live = read_json(root/"live.json")
    assert "paused" in live and live["checkpoint"]["updates"]==2
    with Journal("fixed",root) as log:
        log.emit("starting",phase="fit",settings=settings)
        counter = Counter()
        assert learn(counter,rows(),log,save)==expected
        assert counter.count==STEPS


def test_fit_rejects_unreleased_or_incomplete_pilot(tmp_path,monkeypatch):
    """The diagnostic cannot run on the timing player or an unevaluated pilot."""
    from types import SimpleNamespace

    from go_study import fit_run

    monkeypatch.setattr(fit_run,"RESULT",tmp_path/"absent.json")
    monkeypatch.setattr(fit_run,"RESULTS",tmp_path)
    monkeypatch.setattr(fit_run,"pilot_spec",lambda stage: SimpleNamespace(job=SimpleNamespace(run_id="fixture")))
    with pytest.raises(RuntimeError,match="evaluated"):
        fit_run.train()


def test_reload_prediction_and_summary_must_match():
    """Distinguish a bad fit from a corrupted record, and check the exact endpoint."""
    from go_study.fit_check import check

    d = {"rows":rows(),"trace":trace(),"final":prediction(),"reload":prediction(),
         "summary":summarize(rows(),trace(),prediction())}
    check(d)
    for change in ("reload","summary"):
        bad = deepcopy(d)
        if change=="reload":
            bad["reload"]["values"][0] = .5
        else:
            bad["summary"]["pass"] = False
        with pytest.raises(ValueError):
            check(bad)


def test_fixed_report_keeps_final_prediction_and_all_examples(tmp_path):
    """Show the endpoint even if it is worse than every earlier prediction."""
    from go_study.fit_report import compact, figure, write

    endpoint = prediction()
    endpoint["values"][0] = 0.6
    d = {"rows":rows(),"trace":trace(),"final":endpoint,"reload":endpoint,"size":9,
         "summary":summarize(rows(),trace(),endpoint),"id":"dev-test","source_run":"pilot",
         "at":"2026-12-27T00:00:00.000Z","resources":{"elapsed_s":42,"peaks":{"vram_mib":1024}},"revision":"test"}
    result = compact(d)
    assert result["metrics"][0]["step"]==0 and result["metrics"][-1]["step"]==STEPS
    assert len(result["metrics"])==STEPS+1 and not result["summary"]["pass"]
    assert result["metrics"][-1]["max_value_error"]==pytest.approx(.4)
    assert len(result["positions"])==4
    assert figure(result).size==(1440,535)
    write(result,tmp_path)
    experiment = (tmp_path/"experiment.md").read_text(encoding="utf-8")
    assert all(x["prompt"] in experiment for x in d["rows"])
    assert "did not meet" in experiment and (tmp_path/"learnings.md").exists()
    assert "VRAM MiB 1024" in experiment and "unknown without a tariff" in experiment
