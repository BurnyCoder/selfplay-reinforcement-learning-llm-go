"""Keep board selection, examples, elapsed seconds and observed match points auditable."""
from go_study.analysis import aggregate, gains
from go_study.ledger import block_table, match_table, timing_table
from go_study.registry import DESIGN


def test_timing_report_separates_board_calculation_and_position_rate():
    groups = [{"seconds":1200,"examples":1280},{"seconds":600,"examples":640},
              {"seconds":720,"examples":640}]
    row = {"id":"timing","kind":"timing","size":9,
           "calibration":{"choice":[9,1600],"groups":{"9":groups}}}
    text = timing_table([row])
    assert "5.33" in text and "1,600" in text and "0.8889" in text
    row["blocks"] = [{"block":1,"games":16,"positions":1301,"examples":1280,"evaluations":20000,
                      "seconds":1200,"mean_visited":3.451,"passes":36,"two_pass_games":2,
                      "black":5,"white":10,"draws":1}]
    table = block_table(row)
    assert "1,301" in table and "1,280" in table and "| 21 |" in table
    assert "20,000" in table and "5 / 1 / 10" in table


def test_policy_fit_averages_and_sample_weights_are_separate_from_scores():
    """The policy and its target can move in opposite directions. A last minibatch would hide it."""
    from go_study.ledger import learning_table

    first = {"block":1,"loss":2.0,"policy":1.5,"value_mse":.5,"kl":1.,"top1":.25,
             "entropy":1.2,"target_entropy":.5}
    second = {"block":1,"loss":1.,"policy":.9,"value_mse":.1,"kl":.2,"top1":.75,
              "entropy":.6,"target_entropy":.7}
    table = learning_table({"metrics":[first,second,first|{"block":2}]})
    assert "| 1 | 2 | 1.500 | 1.200 | 0.300 | 0.600 | 0.900 | 0.600 | 50.0% |" in table
    assert "| 2 | 1 | 2.000 | 1.500 | 0.500 | 1.000 | 1.200 | 0.500 | 25.0% |" in table
    assert "win rate" in table
    assert not learning_table({"metrics":[]})


def test_show_search_first_and_keep_sensitivity_denominator_explicit():
    ids = [{"match_seed":2*k+(color==1),"opponent":bot,"opening_id":0,"color":color}
           for k,bot in enumerate(DESIGN["evaluation"]["settings"]) for color in (-1,1)]
    a,b = (aggregate([{**i,"points":p} for i in ids],ids) for p in (0,.5))
    ev = {"scores":{m:{"start":a,"final":b} for m in ("puct","direct")},
          "gains":{m:gains(a["panels"],b["panels"]) for m in ("puct","direct")},
          "overlap":{"families":[0],"remaining":0},"sensitivity_gains":{"puct":{},"direct":{}},
          "scheduled":48,"executed":48,"seconds":100}
    text = match_table(ev)
    assert text.index("Search") < text.index("Direct")
    assert "+50.00" in text and "0 / 2 / 0" in text and "No openings remain" in text
    assert match_table(None)==""
