"""Exercise the local viewer in a real browser using only fixture moves and synthetic telemetry.

Install with uv run --no-sync playwright install chromium --only-shell.
https://playwright.dev/python/docs/test-assertions
"""
import re
import threading
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from playwright.sync_api import Error, expect, sync_playwright

from go_study.monitor import server
from go_study.records import write_json
from go_study.screenshots import software_browser


@contextmanager
def viewer(live, *, public=False):
    """Use a separate loopback port and file so testing never reads the real player's journal."""
    with sync_playwright() as pw, server(0,live) as app:
        try:
            browser = software_browser(pw)
        except Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("Install the Playwright Chromium headless shell for browser checks")
            raise
        thread = threading.Thread(target=app.serve_forever,daemon=True)
        thread.start()
        try:
            page = browser.new_page(viewport={"width":390,"height":844})
            page.set_default_timeout(6000)
            suffix = "?view=published" if public else ""
            # The first board is created after the asynchronous archive fetch. Waiting for
            # DOMContentLoaded alone can start assertions while the software browser is still loading.
            # https://playwright.dev/python/docs/api/class-locator#locator-wait-for
            page.goto(f"http://127.0.0.1:{app.server_port}/"+suffix,wait_until="commit",timeout=90000)
            page.locator("#board svg").wait_for(timeout=90000)
            yield page
        finally:
            browser.close()
            app.shutdown()
            thread.join(5)


def observation(age=0):
    """A model decision before a training update. The timestamp controls the stale indicator."""
    stamp = (datetime.now(UTC)-timedelta(seconds=age)).isoformat()
    job = {"run_id":"dev-fixture","search":"puct","start":"post","arm":"A","band":0}
    spec = {"size":9,"blocks":16,"volume":3072,"trials":16,"parallel":16,"job":job}
    return {"at":stamp,"run_id":job["run_id"],"starting":{"settings":spec,"phase":"training"},
            "blocks":[{"block":1,"seconds":1800.,"source":"pure","at":stamp}],
            "resources":{"elapsed_s":40,"gpu_percent":60},"checkpoint":{"at":stamp,"block":2,"updates":48},
            "collected":{"block":1,"positions":3700},"update":{"step":48,"top1":0.125},
            "move":{"at":stamp,"ply":5,"board":["........."]*9,"turn":1,"last":0,"action":"A1",
                    "prompt":"board example","game":"dev-fixture/b02/g0000001","block":2,"active":14,
                    "visits":[16]+[0]*81,"policy":[1.]+[0.]*81}}


def test_late_pause_and_finished_labels(tmp_path):
    """A stale or completed worker must never describe a live board or a previous block's count."""
    file = tmp_path/"view.json"
    with viewer(file) as page:
        # Start the freshness clock after Chromium has started. The app polls the journal
        # serially and each request can take ten seconds before it times out.
        write_json(file,observation())
        expect(page.locator("#move")).to_have_text("Black plays A1",timeout=30000)
        expect(page.locator("#label")).to_have_text(re.compile("Live"))
        expect(page.locator("#operation")).to_contain_text("48 / 768")
        expect(page.locator("#phaseDetail")).to_contain_text("7.50 h")
        expect(page.locator("#phaseDetail")).to_contain_text("3,072 / 49,152")
        expect(page.locator("#operation")).not_to_contain_text("3,700")
        expect(page.locator("#machine")).to_contain_text("12.5%")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.locator('[data-mode="input"]').click()
        expect(page.locator("#detail")).to_contain_text("board example")
        for record,label in ((observation(200),"Snapshot"),({**observation(),"paused":{}},"Paused"),
                             ({**observation(),"verified":{}},"Finished")):
            write_json(file,record)
            expect(page.locator("#label")).to_contain_text(label,timeout=30000)
            expect(page.locator("#number")).not_to_have_text("Live")
            expect(page.locator("#phaseDetail")).not_to_contain_text("7.50 h")
        page.locator("#follow").click()
        expect(page.locator("#turn")).to_be_enabled()
        page.locator("#turn").press("End")
        expect(page.locator("#context")).to_contain_text("final score",ignore_case=True)


def test_show_both_head_to_head_colors_for_the_same_opening(tmp_path):
    """Use an isolated display fixture so neither score can come from the live worker."""
    games = [{"opening_id":i,"mode":mode,"color":side,"margin":1,"points":(side+1)/2,
              "moves":[1,2,49,49],"board":["......."]*6+[".XO...."]}
             for mode in ("puct","direct") for side in (1,-1) for i in range(2)]
    record = {"size":7,"openings":[[1,2],[2,1]],"games":games,
              "scores":{mode:{"games":4,"points":2,"wins":2,"losses":2,"draws":0} for mode in ("puct","direct")}}
    with viewer(tmp_path/"absent.json",public=True) as page:
        expect(page.locator("#completed")).to_have_text(re.compile(r"\d+"))
        # A record without first-move evidence may not inherit boards or captions from another run.
        expect(page.locator("#firstMoves svg")).to_have_count(2)
        page.evaluate("d=>showDuel(d)",record)
        expect(page.locator("#firstMoves")).to_be_hidden()
        expect(page.locator("#pickTrained")).to_be_empty()
        expect(page.locator("#statsInitial")).to_be_empty()
        page.locator("#duelMode").select_option("direct")
        page.locator("#duelOpening").select_option("1")
        expect(page.locator("#duelMoves")).to_contain_text("C1 B1")
        expect(page.locator("#duelBlack")).to_contain_text("Win")
        expect(page.locator("#duelWhite")).to_contain_text("Loss")
        expect(page.locator("#duelSummary")).to_contain_text("2 wins, 0 draws, 2 losses")
        record["scores"]["direct"].update(points=1.5,wins=1,draws=1)
        page.evaluate("d=>showDuel(d)",record)
        expect(page.locator("#duelSummary")).to_contain_text("1 win, 1 draw, 2 losses")
        assert page.locator("#headToHead svg").count()==2
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_compare_uses_one_selected_run_for_every_opening_and_score(tmp_path):
    """Keep the original pilot visible, even after evaluating another player."""
    from go_study.records import read_json

    d = read_json(Path("docs/data/study.json"))["duel"]
    later = {**d,"label":"Base, first block","id":"dev-match-base",
             "scores":{**d["scores"],"puct":{"points":32,"games":32,"wins":32,"draws":0,"losses":0}},
             "games":[dict(g,points=1,margin=g["color"]) for g in d["games"]]}
    with viewer(tmp_path/"absent.json",public=True) as page:
        expect(page.locator("#headToHead")).to_be_visible()
        page.evaluate("d=>showDuel(d[0],[d[1]])",[d,later])
        expect(page.locator("#duelCase")).to_have_value("dev-match-base")
        expect(page.locator("#headToHead svg")).to_have_count(4)
        for side in ("Initial","Trained"):
            row = next(x for x in d["first_moves"] if x["mode"]=="puct" and x["side"]==side and not x["i"])
            expect(page.locator("#pick"+side)).to_contain_text(row["move"])
            expect(page.locator("#stats"+side)).to_contain_text(f"{row['q']:+.3f}")
        expect(page.locator("#duelSummary")).to_contain_text("32 wins")
        expect(page.locator("#duelWhite")).to_contain_text("Win")
        page.select_option("#duelCase",d["id"])
        expect(page.locator("#duelSummary")).to_contain_text("32 losses")
        expect(page.locator("#duelWhite")).to_contain_text("Loss")
        page.select_option("#duelOpening","1")
        expect(page.locator("#duelWhite")).to_contain_text("Loss")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_saved_replay_is_available_without_live_training(tmp_path):
    """The pilot restart stays independent of live events and only exposes paired differences."""
    from go_study.records import read_json
    from go_study.recovery import SUMMARY

    evidence = read_json(SUMMARY)
    with viewer(tmp_path/"missing.json",public=True) as page:
        # A timestamped public observation is separate from the live worker.
        source = read_json(SUMMARY.parents[2]/"docs/data/study.json")
        if "projection" in source:
            page.locator("#workload summary").click()
            expect(page.locator("#estimate")).to_have_text(source["projection"])
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        if "snapshot" in source:
            expect(page.locator("#observation")).to_contain_text(source["snapshot"])
        control = page.locator("#retryStep")
        expect(control).to_be_visible()
        expect(page.locator("#retryTotals")).to_contain_text(f"{evidence['changed_moves']:,} of")
        control.press("Home")
        expect(page.locator("#retryMeasure")).to_contain_text(f"Update {evidence['steps'][0]['step']}")
        control.press("End")
        last = evidence["steps"][-1]
        expect(page.locator("#retryMeasure")).to_contain_text(f"Update {last['step']}")
        expect(page.locator("#retryMeasure")).to_contain_text(f"{last['changed_moves']} different")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_fit_status_uses_its_own_budget_and_never_claims_matches(tmp_path):
    """Fitting a selected mini-batch is separate from collecting games and scoring matches."""
    row = observation()
    row.pop("move")
    row["starting"]["phase"] = "fit"
    row["starting"]["settings"] = {"job":{"run_id":row["run_id"]},"updates":128,"batch":4}
    file = tmp_path/"view.json"
    write_json(file,row)
    with viewer(file) as page:
        expect(page.locator("#operation")).to_contain_text("48 / 128")
        expect(page.locator("#phaseDetail")).to_contain_text("4 positions")
        expect(page.locator("#phaseDetail")).not_to_contain_text("simulations")
        expect(page.locator("#lastBatch")).to_be_hidden()


def test_live_paired_opening_is_playing_before_any_batch_finishes(tmp_path):
    """The displayed opponent move still tells us which color the trained pilot plays."""
    row = observation()
    row["starting"]["phase"] = "evaluation"
    row["run_id"] += "-evaluation"
    row["move"].update(mode="puct",checkpoint="final",opponent="start",role="start",turn=-1)
    file = tmp_path/"pair.json"
    write_json(file,row)
    with viewer(file) as page:
        expect(page.locator("#operation")).to_contain_text("First batch")
        expect(page.locator("#phaseDetail")).to_contain_text("trained Black")
        expect(page.locator("#lastBatch")).to_be_hidden()
        # A real move advances both clocks. The monitor ignores duplicate snapshots.
        row["at"] = datetime.now(UTC).isoformat()
        row["move"].update(turn=1,ply=6,at=row["at"])
        write_json(file,row)
        expect(page.locator("#phaseDetail")).to_contain_text("trained White",timeout=6000)


def test_local_match_reports_only_the_actual_batch(tmp_path):
    """A direct prediction should not look like a search or imply a completed opponent panel."""
    row = observation()
    row["starting"]["phase"] = "evaluation"
    row["run_id"] += "-evaluation"
    row["move"].update(mode="direct",opponent="tactical",role="player",checkpoint="final",visits=[0]*82)
    row["matches"] = {"mode":"puct","opponent":"uct","checkpoint":"start","completed":8,
                      "scheduled":192,"games":8,"batch_points":3.5}
    file = tmp_path/"match.json"
    write_json(file,row)
    with viewer(file) as page:
        expect(page.locator("#context")).to_contain_text("Direct")
        expect(page.locator("#description")).not_to_contain_text("search visits")
        expect(page.locator("#operation")).to_contain_text("8 / 192")
        expect(page.locator("#lastBatch")).to_contain_text("3.5 / 8")
        expect(page.locator("#lastBatch")).to_contain_text("uct")
        expect(page.locator("#lastBatch")).to_contain_text("start")
        expect(page.locator("#lastBatch")).to_contain_text("43.8%")


def test_pilot_value_selector_links_each_example_to_its_own_block(tmp_path):
    """The first recorded missed win may still end in a real win by that player."""
    from go_study.draw_scores import RESULT as DRAW_RESULT
    from go_study.records import read_json
    from go_study.value_check import RESULT

    d = read_json(RESULT)
    scores = read_json(DRAW_RESULT)["blocks"]
    with viewer(tmp_path/"absent.json",public=True) as page:
        expect(page.locator("#valueReplay")).to_be_visible(timeout=4500)
        movie = page.locator("#drawMovie video")
        expect(movie).to_be_visible()
        example = next(b["examples"]["both"] for b in scores if "both" in b["examples"])
        black,white = example["placed"]
        expect(page.locator("#drawScore")).to_contain_text(f"{black} = {white} + {black-white}")
        assert movie.evaluate("v=>v.controls && !v.autoplay && v.preload==='none' && v.paused")
        movie.evaluate("v=>v.play()")
        page.wait_for_function("document.querySelector('#drawMovie video').currentTime > 0",timeout=6000)
        assert movie.evaluate("v=>v.videoWidth===1280 && v.videoHeight===720")
        movie.evaluate("v=>{v.pause();v.currentTime=v.duration-1}")
        page.wait_for_function("""() => {
            const v=document.querySelector('#drawMovie video');
            return !v.seeking && v.currentTime >= v.duration-1.1;
        }""",timeout=6000)
        for row in d["blocks"]:
            page.locator("#valueBlock").select_option(str(row["block"]))
            expect(page.locator("#valueError")).to_contain_text(f'{row["all"]["network"]:.4f}')
            for source in ("network","search"):
                expect(page.locator("#valueError")).to_contain_text(f'{row["opening"][source]:.4f}')
            score = scores[row["block"]-1]
            expect(page.locator("#drawCounts")).to_contain_text(f'{score["neither"]} of {score["draws"]} draws')
            expect(page.locator("#drawCounts")).to_contain_text(
                f'{score["selected_draws"]:,} of {score["selected"]:,} selected')
            ex = row["passes"]["example"]
            if ex:
                assert page.locator("#valuePrompt").inner_text().strip()==ex["prompt"].strip()
                expect(page.locator("#valueChoice")).to_contain_text(ex["actual"])
                expect(page.locator("#valueChoice")).to_contain_text(ex["id"])
            else:
                expect(page.locator("#valuePrompt")).to_be_hidden()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_paired_move_and_score_labels_change_together(tmp_path):
    """Inject fixture data into a local page only. No synthetic measurements enter a release."""
    sample = {"board":["......."]*7,"prompt":"test input","moves":[
        {"move":1,"action":"B1","mode":"puct","checkpoint":"start","probability":.65,
         "visits":12,"value":.55,"actual_points":.5,"margin":0},
        {"move":49,"action":"pass","mode":"direct","checkpoint":"final","probability":.8,
         "visits":None,"value":-.4,"actual_points":0,"margin":-9}]}
    with viewer(tmp_path/"absent.json",public=True) as page:
        page.wait_for_function("() => typeof data !== 'undefined' && data?.counts")
        page.evaluate("""paired=>{
          const run={id:"test-player",kind:"development",paired,
            evaluation:{scores:{puct:{start:{n:2}},direct:{final:{n:2}}}}};
          matchReplay([run]);
        }""",sample)
        expect(page.locator("#matchOutput")).to_contain_text("B1")
        expect(page.locator("#matchOutput")).to_contain_text("12 visits")
        page.locator("#matchStage").select_option(index=1)
        expect(page.locator("#matchOutput")).to_contain_text("pass")
        expect(page.locator("#matchOutput")).not_to_contain_text("visits")
        expect(page.locator("#matchPrompt")).to_have_text("test input")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_language_replay_text_is_exact_and_selectable(tmp_path):
    """The historic action and a separate generated recommendation can disagree."""
    answer = "Move: B1\nReason: Some <b>text</b>."
    example = {"label":"A","active":"first","board":["......."]*7,"played":"A1",
               "answers":{"first":{"answer":answer,"prompt":"Board","finding":"legal","stop":"eos"},
                          "start":{"answer":"bad","prompt":"Board","finding":"unparsed","stop":"limit"}}}
    with viewer(tmp_path/"absent.json",public=True) as page:
        page.wait_for_function("() => typeof data !== 'undefined' && data?.counts")
        page.evaluate("d=>languageReplay(d)",{"boards":[example],"note":"test"})
        expect(page.locator("#languageStage")).to_have_value("first")
        assert page.locator("#languageAnswer").text_content()==answer
        expect(page.locator("#languagePrompt")).to_have_text("Board")
        expect(page.locator("#languageHistory")).to_contain_text("A1")
        expect(page.locator("#languageBoard svg")).to_have_count(1)
        page.select_option("#languageStage","start")
        expect(page.locator("#languageAnswer")).to_have_text("bad")
        expect(page.locator("#languageCheck")).to_contain_text("unparsed")
        page.evaluate("languageReplay(null)")
        expect(page.locator("#languageAnswer")).to_have_text("")
        expect(page.locator("#languageResults")).to_be_hidden()


def test_show_capture_without_changing_the_actual_outcome(tmp_path):
    """Mark a one-move alternative explicitly and keep its missing search value unknown."""
    action = {"name":"D1","p":.1,"visits":16,"q":-.2,"action":3,"stones":0}
    alt = {"name":"B1","p":.05,"visits":0,"q":None,"action":1,"stones":1}
    r = {"opening":1,"color":"Black","ply":3,"length":5,"margin":-8,"outcome":"loss",
         "board":["......."]*5+["X......","O......"],"counts":[0]*3+[16]+[0]*46,
         "actual":["......."]*5+["X......","O..X..."],"alternative":["......."]*5+["X......",".X....."],
         "capture":alt,"played":action,"value":.4,"prompt":"fixture input"}
    d = {"id":"fixture","label":"Test","captures":{"examples":{"loss":r}}}
    with viewer(tmp_path/"absent.json",public=True) as page:
        page.wait_for_function("() => typeof data !== 'undefined' && data?.counts")
        page.evaluate("d=>captureReplay([d])",d)
        expect(page.locator("#captureReplay")).to_be_visible()
        expect(page.locator("#captureAction")).to_contain_text("D1")
        expect(page.locator("#captureResult")).to_contain_text("lost by 8")
        page.select_option("#captureView","alternative")
        expect(page.locator("#captureAction")).to_contain_text("B1")
        expect(page.locator("#captureAction")).to_contain_text("no return estimate")
        expect(page.locator("#captureResult")).to_contain_text("lost by 8")
        expect(page.locator("#captureReplay svg")).to_have_count(2)
        expect(page.locator("#capturePrompt")).to_have_text("fixture input")
        page.evaluate("captureReplay([])")
        expect(page.locator("#captureReplay")).to_be_hidden()
        expect(page.locator("#captureReplay svg")).to_have_count(0)


def test_published_view_uses_only_recorded_data(tmp_path):
    """The reproducible screenshots must not reflect the private training stream."""
    from go_study.records import read_json
    from go_study.registry import ROOT
    from go_study.screenshots import capture

    path = tmp_path/"live.json"
    write_json(path,observation())
    frozen = read_json(ROOT/"docs/data/study.json")["example"]
    with viewer(path,public=True) as page:
        expect(page.locator("#label")).to_have_text(frozen["label"],ignore_case=True)
        review = read_json(ROOT/"docs/data/study.json").get("review")
        if review:
            expect(page.locator("#replayCounts")).to_contain_text(f"{review['games']:,}")
            expect(page.locator("#replayRules tbody tr")).to_have_count(2)
            for i, key in enumerate(("sampled_known_loss", "greedy_known_loss")):
                expect(page.locator("#replayRules tbody tr").nth(i).locator("td").last).to_have_text(
                    str(review[key]))
        for width in (390,1440):
            pixels = capture(page,frozen,width)
            assert pixels.startswith(b"\x89PNG") and len(pixels)>10000
            if width==390:
                assert page.locator("#detail").evaluate("el=>el.scrollHeight<=el.clientHeight")
            expect(page.locator("#stream")).to_have_text("Published records")
            expect(page.locator("#telemetry")).to_be_hidden()
            assert not page.evaluate("performance.getEntriesByType('resource').some(r=>r.name.endsWith('live.json'))")
        # A block change should replace all denominators, including the actual full-budget baseline.
        example = next(r["search_diagnostics"] for r in read_json(ROOT/"docs/data/study.json")["runs"]
                       if r.get("search_diagnostics",{}).get("early"))
        page.locator("#searchRun").select_option(example["run_id"])
        for i,b in enumerate(example["early"]["blocks"]):
            page.locator("#searchBlock").select_option(str(b["block"]))
            pairs = page.locator("#searchBars progress").evaluate_all("els=>els.map(e=>[e.value,e.max])")
            counts = [b["repeat"],b["neutral"],example["blocks"][i]["opening"]["same_target"]]
            assert pairs==[[n,b["decisions"]] for n in counts]
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_self_play_choice_keeps_raw_value_separate_from_search_and_outcome(tmp_path):
    """Both signs must be relative to the mover, and a missing visit has no score."""
    from go_study.decision_examples import FILE, check
    from go_study.records import read_json

    win,miss = check(read_json(FILE))
    with viewer(tmp_path/"none",public=True) as page:
        for i,r in enumerate([win,miss]):
            page.select_option("#tracePick",str(i))
            expect(page.locator("#tracePrompt")).to_have_text(r["prompt"])
            expect(page.locator("#traceBoard svg")).to_have_count(1)
            expect(page.locator("#traceWhy")).to_contain_text(r["played"])
            expect(page.locator("#traceWhy")).to_contain_text("won by 7" if not i else "lost by 8")
            expect(page.locator("#traceRows tr")).to_have_count(len(r["table"]))
            expect(page.locator("#traceRows tr").last.locator("td").last).to_have_text("+1.000" if not i else "—")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
