"""Exercise single-step, missing, and long reinforcement learning traces without running a model."""
from go_study.diagnostics import chart, interpretation, series


def measured():
    return {"id":"example","kind":"timing","updates":2,"games":3,"metrics":[
                {"block":1,"step":1,"policy":3.2,"value_mse":1.25},
                {"block":2,"step":2,"policy":2.7,"value_mse":1.45}],
            "blocks":[{"block":1,"mean_reward":0,"mean_visited":None,"positions":130,"games":1},
                      {"block":2,"mean_reward":.03,"mean_visited":2.75,"positions":180,"games":2}],
            "audit":{"replay":{"steps":2,"examples":128,"maximum_error":{"loss":1e-6}},
                     "changes":{"final":{"text":{"parameters":100,"changed":80},
                                         "adapters":{"modules":3,"changed":2},
                                         "value":{"parameters":7,"changed":7}}}}}


def test_missing_search_is_not_a_zero_step_and_rewards_keep_sign():
    row = measured()
    assert series(row,"mean_visited")==[(2,2.75)]
    assert series(row,"mean_reward")==[(1,0),(2,.03)]
    assert series(row,"value_mse")==[(1,1.25),(2,1.45)]
    assert "2 of 3" in interpretation(row)
    assert "128" in interpretation(row)
    image = chart(row)
    assert image.width==1440 and image.height==850
    row["metrics"] = []
    row["blocks"][1]["mean_visited"] = None
    assert chart(row).size==image.size

def test_each_run_keeps_its_own_chart_and_the_pilot_cannot_move(tmp_path):
    """The latest graphic must not overwrite training evidence for a prior model."""
    from go_study.diagnostics import gallery, pilot_row

    first = measured()
    second = dict(first,id="new",games=9)
    data = {"runs":[first,second],"duel":{"source":first["id"]}}
    gallery(data["runs"],tmp_path)
    assert (tmp_path/"training.png").read_bytes()==(tmp_path/"training-new.png").read_bytes()
    assert (tmp_path/"training-example.png").read_bytes()!=(tmp_path/"training-new.png").read_bytes()
    assert pilot_row(data) is first
    assert pilot_row(dict(data,runs=[first])) is None
    assert pilot_row({"runs":[first,second]}) is None
