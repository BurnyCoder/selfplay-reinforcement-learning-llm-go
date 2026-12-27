"""Check unfinished search output in the live viewer before any moves have been played."""
from datetime import UTC, datetime

from playwright.sync_api import expect
from test_dashboard import observation, viewer

from go_study.records import write_json


def test_reasons_belong_to_their_own_question(tmp_path):
    file = tmp_path/"view.json"
    d = observation()
    del d["move"]
    d.update(reason_prompts={"sequence":7,"prompts":["old","new board"]},
             explaining={"sequence":8,"tokens":[[1],[2,3]],"reasons":["old answer","new answer\nline two"]})
    write_json(file,d)
    with viewer(file) as page:
        expect(page.locator("#analysisStream")).to_be_visible()
        page.select_option("#analysisRow","1")
        expect(page.locator("#analysisPrompt")).to_have_text("new board")
        expect(page.locator("#analysisWords")).to_have_text("new answer\nline two")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        d.update(at=datetime.now(UTC).isoformat(),reason_prompts={"sequence":9,"prompts":["third board"]})
        write_json(file,d)
        expect(page.locator("#analysisPrompt")).to_have_text("third board")
        expect(page.locator("#analysisWords")).not_to_contain_text("new answer")
        d.update(at=datetime.now(UTC).isoformat(),prediction={"sequence":10,"prompts":["third board"],
                 "reasons":["done"],"tokens":[[6,7,8]],"stops":["eos"]})
        write_json(file,d)
        expect(page.locator("#analysisWords")).to_have_text("done")
        expect(page.locator("#analysisStatus")).to_contain_text("complete")
