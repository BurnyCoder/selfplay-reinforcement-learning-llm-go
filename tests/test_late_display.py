"""The earlier pilot and both language panels must keep their own boards and explanations."""
import re

from go_study import az_late
from go_study.records import read_json
from go_study.registry import ROOT


def test_independent_board_ids():
    ids = re.findall(r' id="([^"]+)"',(ROOT/"docs/index.html").read_text(encoding="utf-8"))
    assert not {key for key in ids if ids.count(key)>1}
    assert {"passBoard","valueBoard","lateBoard","lateResponse"}.issubset(ids)


def test_late_text_and_figure_are_computed_from_the_archive():
    record = az_late.surface(read_json(az_late.PATH))
    detail = az_late.markdown(record,full=True)
    assert record["summary"] in detail and record["method"] in detail
    for case in record["cases"]:
        assert case["description"] in detail and case["issue"] in detail
        assert case["action"] in detail and case["answer"].strip()[:28] in detail
        assert ", ".join(case["sequence"]) in detail
        assert f"{case['played']['mixed']:.2%}" in detail
    assert az_late.figure(record).size==(1440,1039)
