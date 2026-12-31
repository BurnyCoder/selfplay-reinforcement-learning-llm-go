"""Regenerate the public dashboard figures without exposing any local training output.

Capture the same position in both views using the recorded replay, not an outcome-dependent
selection. https://playwright.dev/python/docs/screenshots
"""
import math
import threading
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

from .monitor import SITE, server


def software_browser(pw):
    """Keep screenshots and viewer tests on software rendering even on a GPU host."""
    return pw.chromium.launch(headless=True, args=["--disable-gpu", "--disable-webgl"])


def capture(page,example,width):
    """Include the full board and action, choosing the input tab for the phone layout."""
    page.set_viewport_size({"width":width,"height":2100})
    expect(page.locator("#label")).to_have_text(example["label"],ignore_case=True)
    expect(page.locator("#telemetry")).to_be_hidden()
    mode = "input" if width<760 else "visits"
    page.locator(f'[data-mode="{mode}"]').click()
    page.evaluate("document.fonts.ready")
    if page.evaluate("document.documentElement.scrollWidth > innerWidth"):
        raise ValueError("Horizontal dashboard overflow")
    if page.evaluate("performance.getEntriesByType('resource').some(r=>r.name.endsWith('live.json'))"):
        raise ValueError("Local telemetry requested during public rendering")
    # Clicking a tab scrolls the page. Align the crop with the saved observation, not an
    # arbitrary line of a model reply. Bounding boxes are relative to the current viewport.
    # https://playwright.dev/python/docs/api/class-locator#locator-bounding-box
    top = page.locator("#observation")
    if not top.is_visible():
        top = page.locator("#replay")
    top.evaluate("el => window.scrollBy({top:el.getBoundingClientRect().top-24,behavior:'instant'})")
    box = page.locator("#replay").bounding_box()
    bottom = math.ceil(box["y"]+box["height"])+24
    if box["y"] < 0 or bottom > page.viewport_size["height"]:
        raise ValueError("Replay does not fit in the screenshot")
    area = {"x":0,"y":0,"width":width,"height":bottom}
    return page.screenshot(clip=area,animations="disabled",scale="css")


def figures(example):
    """Use a throwaway loopback monitor with a nonexistent journal, never the active worker."""
    with TemporaryDirectory() as tmp, server(0,Path(tmp)/"absent.json") as service:
        thread = threading.Thread(target=service.serve_forever,daemon=True)
        thread.start()
        try:
            with sync_playwright() as pw:
                browser = software_browser(pw)
                page = browser.new_page(reduced_motion="reduce")
                page.goto(f"http://127.0.0.1:{service.server_port}/?view=published",wait_until="domcontentloaded")
                page.locator("#board svg").wait_for()
                for name,width in (("player",1440),("phone-player",390)):
                    image = capture(page,example,width)
                    (SITE/"assets"/f"{name}.png").write_bytes(image)
                browser.close()
        finally:
            service.shutdown()
            thread.join(5)
