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
