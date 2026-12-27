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
